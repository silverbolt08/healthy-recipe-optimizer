"""Deliverable 3 - Recipe Optimization Algorithm.

Formulation (a multiple-choice integer linear program)
-----------------------------------------------------
For every ingredient i the substitution engine supplies a set of options
O_i = {keep, reduce by r, replace fraction f with s, ...}.  Binary variable
x_io = 1 when option o is chosen for ingredient i.

    minimise   sum_io x_io * [ sum_n w_n * N_n(o) / D_n  +  lambda * v_i * (1 - sim_o) ]
               '-------- goal objective --------'   '----- identity loss -----'

    s.t.       sum_o x_io = 1                              (one option per ingredient)
               sum_io [o != keep] x_io <= K                (at most K edits)
               sum_io v_i (1 - sim_o) x_io <= 1 - P_min    (identity preservation >= P_min)
               L_n <= sum_io N_n(o) x_io <= U_n            (goal ratio constraints and
                                                            guards: other "bad" nutrients
                                                            may not rise > 10%, protein
                                                            may not collapse)
               m_lo <= sum_io grams(o) x_io <= m_hi       (yield stays similar)

N_n(o) is the nutrient total of option o, D_n the original recipe total (so
the objective is in "% of original"), w_n the goal weights, v_i the
ingredient's identity weight (mass share + uniform share, x3 for signature
ingredients) and sim_o the option's culinary similarity.  Nutrient totals are
additive over ingredients, so the model is exactly linear and HiGHS (via
scipy.optimize.milp) solves it to proven optimality in milliseconds.

A greedy local search and a naive "swap every flagged ingredient" heuristic
are provided as baselines for Deliverable 4.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .analysis import NutritionReport, analyze_recipe
from .goals import Goal, denominators, goal_improvement, goal_score
from .knowledge import default_knowledge
from .nutrition_db import DAILY_VALUES, NEGATIVE_NUTRIENTS, NUTRIENT_LABELS, NUTRIENTS
from .parser import Ingredient
from .recipe import Recipe
from .substitution import (Option, SubstitutionKB, default_kb, detect_contexts, generate_options,
                           identify_problem_ingredients, ingredient_weights, signature_ingredients)

METHODS = {"ilp": "Exact ILP (HiGHS)", "greedy": "Greedy local search", "naive": "Naive swap-all baseline"}


@dataclass
class OptimizerSettings:
    """User-tunable limits of the optimisation: identity floor, change limit, guards, similarity model."""
    min_preservation: float = 0.75       # P_min: required identity preservation (0-1)
    preservation_weight: float = 0.3     # lambda: value of identity vs. nutrition in the objective
    max_changes: int | None = 4          # K
    locked: frozenset = frozenset()      # ingredient indices that must not change
    signature: frozenset | None = None   # protected "identity" ingredients; None = auto-detect
    explore: bool = False                # include data-driven (non-curated) candidates
    guard_tolerance: float = 0.10        # other negative nutrients may rise at most this much
    protein_floor: float = 0.75          # keep >= this share of protein unless the goal says otherwise
    mass_bounds: tuple = (0.7, 1.3)      # optimised mass / original mass
    similarity_model: str = "hybrid"     # expert | hybrid | data (see substitution.SIMILARITY_MODELS)
    knowledge: object | None = None      # a CulinaryKnowledge to use instead of the default one


@dataclass
class Problem:
    """One optimisation instance: the recipe, goal, options per ingredient and normalisers."""
    recipe: Recipe
    goal: Goal
    settings: OptimizerSettings
    contexts: set
    signature: set
    weights: list                        # identity weight v_i per ingredient
    options: list                        # list[list[Option]]; options[i][0] is "keep"
    totals: dict                         # original nutrient totals
    denom: dict
    mass: float

    def loss(self, opt: Option) -> float:
        """Identity lost by choosing this option (ingredient weight x dissimilarity)."""
        return self.weights[opt.index] * (1.0 - opt.similarity)

    def cost(self, opt: Option) -> float:
        """Objective contribution of an option: goal score plus lambda x identity loss."""
        return goal_score(opt.nutrients, self.goal, self.denom) + self.settings.preservation_weight * self.loss(opt)

    def nutrient_bounds(self) -> list[tuple[str, float, float]]:
        """Lower/upper bounds on nutrient totals from the goal's ratios and the guards."""
        s, g, t = self.settings, self.goal, self.totals
        slack = {n: 0.005 * DAILY_VALUES[n] * self.recipe.servings for n in NUTRIENTS}
        out = []
        for n, r in g.min_ratio.items():
            if t[n] > 0:
                out.append((n, r * t[n], np.inf))
        for n, r in g.max_ratio.items():
            out.append((n, -np.inf, r * t[n] + slack[n]))
        for n in NEGATIVE_NUTRIENTS:
            if g.weights.get(n, 0) <= 0 and n not in g.max_ratio:
                out.append((n, -np.inf, (1 + s.guard_tolerance) * t[n] + slack[n]))
        if "protein" not in g.weights and "protein" not in g.min_ratio and t["protein"] > 0:
            out.append(("protein", s.protein_floor * t["protein"], np.inf))
        return out

    def totals_for(self, chosen: list[Option]) -> dict:
        """Nutrient totals of the recipe built from the chosen options."""
        return {n: sum(o.nutrients[n] for o in chosen) for n in NUTRIENTS}

    def is_feasible(self, chosen: list[Option], relax: bool = False) -> bool:
        """True when a choice of options satisfies every constraint of the ILP."""
        s = self.settings
        if s.max_changes is not None and sum(o.kind != "keep" for o in chosen) > s.max_changes:
            return False
        if sum(self.loss(o) for o in chosen) > 1 - s.min_preservation + 1e-9:
            return False
        grams = sum(o.grams for o in chosen)
        if not (s.mass_bounds[0] * self.mass - 1e-6 <= grams <= s.mass_bounds[1] * self.mass + 1e-6):
            return False
        if not relax:
            tot = self.totals_for(chosen)
            for n, lo, hi in self.nutrient_bounds():
                if tot[n] < lo - 1e-9 or tot[n] > hi + 1e-9:
                    return False
        return True


def build_problem(recipe: Recipe, goal: Goal, settings: OptimizerSettings | None = None,
                  kb: SubstitutionKB | None = None) -> Problem:
    """Generate every ingredient's options and the normalisers for one recipe and goal."""
    settings = settings or OptimizerSettings()
    kb = kb or default_kb()
    contexts = detect_contexts(recipe)
    signature = set(settings.signature) if settings.signature is not None else signature_ingredients(recipe, kb)
    knowledge = None
    if settings.similarity_model != "expert" or settings.explore:
        knowledge = settings.knowledge if settings.knowledge is not None else default_knowledge()
    options = [
        generate_options(recipe, i, contexts, kb, goal, signature=i in signature,
                         locked=i in settings.locked, explore=settings.explore,
                         knowledge=knowledge, similarity_model=settings.similarity_model)
        for i in range(len(recipe.ingredients))
    ]
    totals = {n: sum(i.nutrients()[n] for i in recipe.ingredients) for n in NUTRIENTS}
    return Problem(recipe, goal, settings, contexts, signature, ingredient_weights(recipe, signature),
                   options, totals, denominators(totals, recipe.servings), recipe.total_grams)


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
def solve_ilp(prob: Problem, relax: bool = False) -> list[Option] | None:
    """Solve the multiple-choice ILP exactly with HiGHS; None when infeasible."""
    flat = [(i, o) for i, opts in enumerate(prob.options) for o in opts]
    if not flat:
        return []
    nv = len(flat)
    owner = np.array([i for i, _ in flat])
    c = np.array([prob.cost(o) for _, o in flat])
    rows, lb, ub = [], [], []

    def add(row, lo, hi):
        rows.append(np.asarray(row, dtype=float))
        lb.append(lo)
        ub.append(hi)

    for i in range(len(prob.options)):
        add(owner == i, 1, 1)
    s = prob.settings
    if s.max_changes is not None:
        add([o.kind != "keep" for _, o in flat], -np.inf, s.max_changes)
    add([prob.loss(o) for _, o in flat], -np.inf, 1 - s.min_preservation + 1e-9)
    add([o.grams for _, o in flat], s.mass_bounds[0] * prob.mass - 1e-6, s.mass_bounds[1] * prob.mass + 1e-6)
    if not relax:
        for n, lo, hi in prob.nutrient_bounds():
            add([o.nutrients[n] for _, o in flat], lo, hi)

    res = milp(c, integrality=np.ones(nv), bounds=Bounds(0, 1),
               constraints=LinearConstraint(np.vstack(rows), lb, ub), options={"time_limit": 20})
    if res.x is None or res.status != 0:
        return None
    chosen = []
    for i in range(len(prob.options)):
        ks = np.flatnonzero(owner == i)
        chosen.append(flat[ks[np.argmax(res.x[ks])]][1])
    return chosen


def solve_greedy(prob: Problem) -> list[Option]:
    """Best-improvement local search from the original recipe: repeatedly apply
    the single option change that lowers the objective most while staying
    feasible."""
    choice = [0] * len(prob.options)
    while True:
        current = [prob.options[i][j] for i, j in enumerate(choice)]
        best = None
        for i, opts in enumerate(prob.options):
            base = prob.cost(opts[choice[i]])
            for j, opt in enumerate(opts):
                if j == choice[i]:
                    continue
                delta = prob.cost(opt) - base
                if delta >= -1e-9 or (best is not None and delta >= best[0]):
                    continue
                trial = current.copy()
                trial[i] = opt
                if prob.is_feasible(trial):
                    best = (delta, i, j)
        if best is None:
            return current
        choice[best[1]] = best[2]


def solve_naive(prob: Problem) -> list[Option]:
    """Baseline: swap every flagged ingredient for its nutritionally best full
    substitute (or largest reduction), ignoring identity and constraints."""
    flagged = {p.index for p in identify_problem_ingredients(prob.recipe, prob.goal)}
    chosen = []
    for i, opts in enumerate(prob.options):
        if i not in flagged or len(opts) == 1:
            chosen.append(opts[0])
            continue
        full = [o for o in opts[1:] if o.kind == "substitute" and o.fraction >= 0.999] or opts[1:]
        best = min(full, key=lambda o: goal_score(o.nutrients, prob.goal, prob.denom))
        better = goal_score(best.nutrients, prob.goal, prob.denom) < goal_score(opts[0].nutrients, prob.goal, prob.denom)
        chosen.append(best if better else opts[0])
    return chosen


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class OptimizationResult:
    """Outcome of optimising one recipe: chosen options, new recipe, reports and scores."""
    problem: Problem
    chosen: list
    method: str
    status: str
    optimized: Recipe
    original_report: NutritionReport
    optimized_report: NutritionReport
    preservation: float          # weighted identity preservation (1 = unchanged)
    improvement: float           # goal improvement, %
    solve_seconds: float
    notes: list = field(default_factory=list)

    @property
    def recipe(self) -> Recipe:
        """The original recipe."""
        return self.problem.recipe

    @property
    def goal(self) -> Goal:
        """The goal that was optimised."""
        return self.problem.goal

    @property
    def changes(self) -> list[Option]:
        """The options that differ from 'keep', i.e. the edits made."""
        return [o for o in self.chosen if o.kind != "keep"]

    def change_table(self) -> pd.DataFrame:
        """Table of the edits with their similarity, notes and nutrient change per serving."""
        rows = []
        servings = self.recipe.servings
        for o in self.changes:
            orig = self.recipe.ingredients[o.index]
            keep = self.problem.options[o.index][0]
            row = {
                "Original": orig.raw,
                "Change": o.description,
                "Becomes": o.text,
                "Similarity": round(o.similarity, 2),
                "Source": o.source,
                "Why / how": o.note,
            }
            for n in ("kcal", "fat", "sat_fat", "sugar", "sodium", "protein", "fiber"):
                row[f"Δ {NUTRIENT_LABELS[n]} /serving"] = (o.nutrients[n] - keep.nutrients[n]) / servings
            rows.append(row)
        return pd.DataFrame(rows)


def build_optimized_recipe(prob: Problem, chosen: list[Option]) -> Recipe:
    """Assemble the optimised recipe's ingredient lines from the chosen options."""
    ings = []
    for opt in chosen:
        orig = prob.recipe.ingredients[opt.index]
        if opt.kind == "keep":
            ings.append(orig)
            continue
        for comp in opt.components:
            name = comp.food.name if (comp.role == "substitute" and comp.food) else orig.name
            ings.append(Ingredient(raw=comp.text, name=name, grams=comp.grams, food=comp.food,
                                   kind="derived", match_confidence=1.0, estimated=orig.estimated))
    r = prob.recipe
    return Recipe(f"{r.title} ({prob.goal.label.lower()} version)", ings, r.servings,
                  set(prob.contexts), list(r.instructions), r.cuisine, r.id)


def _result(prob: Problem, chosen: list[Option], method: str, status: str, seconds: float,
            notes: list | None = None) -> OptimizationResult:
    optimized = build_optimized_recipe(prob, chosen)
    return OptimizationResult(
        problem=prob, chosen=chosen, method=method, status=status, optimized=optimized,
        original_report=analyze_recipe(prob.recipe), optimized_report=analyze_recipe(optimized),
        preservation=1.0 - sum(prob.loss(o) for o in chosen),
        improvement=goal_improvement(prob.totals, prob.totals_for(chosen), prob.goal, prob.denom),
        solve_seconds=seconds, notes=notes or [],
    )


def optimize(recipe: Recipe, goal: Goal, settings: OptimizerSettings | None = None,
             kb: SubstitutionKB | None = None, method: str = "ilp") -> OptimizationResult:
    """Optimise a recipe for a goal with the ILP, greedy or naive method (Deliverable 3)."""
    prob = build_problem(recipe, goal, settings, kb)
    t0 = time.perf_counter()
    notes = []
    if method == "ilp":
        chosen, status = solve_ilp(prob), "optimal"
        if chosen is None:
            chosen, status = solve_ilp(prob, relax=True), "relaxed"
            notes.append("No solution satisfied every nutrient guard; guards were relaxed.")
        if chosen is None:
            chosen, status = [o[0] for o in prob.options], "infeasible"
            notes.append("No feasible modification: try a lower preservation level or more changes.")
    elif method == "greedy":
        chosen, status = solve_greedy(prob), "heuristic"
    elif method == "naive":
        chosen, status = solve_naive(prob), "baseline"
    else:
        raise ValueError(f"unknown method {method!r}; choose from {list(METHODS)}")
    for n in goal.minimised:
        per_serving = prob.totals[n] / recipe.servings
        if per_serving < 0.05 * DAILY_VALUES[n]:
            notes.append(f"The original is already low in {NUTRIENT_LABELS[n].lower()} "
                         f"({per_serving:.1f} per serving, under 5% of the daily value), so there is little to gain.")
    return _result(prob, chosen, method, status, time.perf_counter() - t0, notes)


def pareto_front(recipe: Recipe, goal: Goal, settings: OptimizerSettings | None = None,
                 kb: SubstitutionKB | None = None, levels=None) -> pd.DataFrame:
    """Trade-off curve by the epsilon-constraint method: for each required
    preservation level P, maximise the goal improvement (lambda ~ 0)."""
    base = settings or OptimizerSettings()
    prob = build_problem(recipe, goal, base, kb)
    levels = levels if levels is not None else np.round(np.arange(0.40, 1.0001, 0.025), 3)
    rows = []
    for p in levels:
        prob.settings = replace(base, min_preservation=float(p), preservation_weight=1e-3)
        chosen = solve_ilp(prob)
        if chosen is None:
            continue
        rows.append({
            "required_preservation": float(p),
            "preservation": 1.0 - sum(prob.loss(o) for o in chosen),
            "improvement": goal_improvement(prob.totals, prob.totals_for(chosen), goal, prob.denom),
            "n_changes": sum(o.kind != "keep" for o in chosen),
            "changes": "; ".join(f"{recipe.ingredients[o.index].name}: {o.description}"
                                 for o in chosen if o.kind != "keep") or "(none)",
        })
    prob.settings = base
    df = pd.DataFrame(rows, columns=["required_preservation", "preservation", "improvement", "n_changes", "changes"])
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["changes"]).sort_values("preservation", ascending=False).reset_index(drop=True)
    best, efficient = -np.inf, []
    for imp in df["improvement"]:
        efficient.append(imp > best + 1e-9)
        best = max(best, imp)
    df["pareto_efficient"] = efficient
    return df
