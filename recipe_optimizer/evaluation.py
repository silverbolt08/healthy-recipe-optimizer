"""Deliverable 4 - Nutritional & Recipe-Quality Evaluation.

Nutritional metrics
    per-nutrient change per serving (absolute and %), goal improvement,
    Nutri-Score (points and grade), FSA traffic-light score, WHO-guideline score.
Recipe-preservation metrics (independent of the optimiser's own objective)
    * weighted identity preservation (WIP): the optimiser's similarity-weighted score
    * ingredient Jaccard: overlap of the sets of foods used
    * mass cosine similarity between the food-mass vectors
    * mass overlap: share of the original ingredient mass kept unchanged
    * food-group cosine: similarity of the composition by food category
    * unchanged fraction: share of ingredient lines left untouched
Culinary metrics from external databases (knowledge.py; None when not built)
    * flavor retention: cosine of the recipe's FlavorDB flavor-descriptor profile before/after
    * cuisine typicality ratio: mean prevalence of the ingredients in the recipe's cuisine
      (CulinaryDB) after / before
    * pairing coherence change: mean pairwise PMI of the ingredients (CulinaryDB) after - before
Trade-off
    efficiency = goal improvement per percentage point of identity lost, and
    the Pareto front (optimizer.pareto_front).
"""
from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from .analysis import NutritionReport
from .goals import GOALS, Goal
from .knowledge import default_knowledge
from .nutrition_db import NUTRIENT_LABELS, NUTRIENTS, unit_of
from .optimizer import METHODS, OptimizationResult, OptimizerSettings, optimize
from .recipe import Recipe
from .substitution import SubstitutionKB, default_kb


def _pct(old: float, new: float) -> float:
    return 100.0 * (new - old) / old if abs(old) > 1e-9 else float("nan")


def nutrient_comparison(orig: NutritionReport, opt: NutritionReport) -> pd.DataFrame:
    """Per-serving nutrients before and after, with absolute and % change and % DV."""
    rows = []
    for n in NUTRIENTS:
        o, p = orig.per_serving[n], opt.per_serving[n]
        rows.append({
            "Nutrient": NUTRIENT_LABELS[n], "key": n, "Unit": unit_of(n),
            "Original / serving": o, "Optimized / serving": p,
            "Change": p - o, "Change %": _pct(o, p),
            "Original % DV": orig.percent_dv[n], "Optimized % DV": opt.percent_dv[n],
        })
    return pd.DataFrame(rows)


def _mass_by(recipe: Recipe, key) -> dict:
    out: dict = defaultdict(float)
    for ing in recipe.ingredients:
        if ing.grams > 1e-9:
            out[key(ing)] += ing.grams
    return out


def _cosine(a: dict, b: dict) -> float:
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def preservation_metrics(result: OptimizationResult) -> dict:
    """How much of the original recipe survives: identity, overlap, cosine and unchanged-line metrics."""
    food_key = lambda i: i.food.name if i.food else f"?{i.name}"  # noqa: E731
    cat_key = lambda i: i.food.category if i.food else "unknown"  # noqa: E731
    a, b = _mass_by(result.recipe, food_key), _mass_by(result.optimized, food_key)
    ca, cb = _mass_by(result.recipe, cat_key), _mass_by(result.optimized, cat_key)
    union = set(a) | set(b)
    return {
        "identity_preservation": result.preservation,
        "ingredient_jaccard": len(set(a) & set(b)) / len(union) if union else 1.0,
        "mass_cosine": _cosine(a, b),
        "mass_overlap": sum(min(a[k], b.get(k, 0)) for k in a) / (sum(a.values()) or 1.0),
        "food_group_cosine": _cosine(ca, cb),
        "unchanged_fraction": sum(o.kind == "keep" for o in result.chosen) / max(1, len(result.chosen)),
        "n_changes": len(result.changes),
    }


def nutrition_metrics(result: OptimizationResult) -> dict:
    """Goal improvement, % change per nutrient and the health scores before and after."""
    o, p = result.original_report, result.optimized_report
    out = {"goal_improvement_pct": result.improvement}
    for n in NUTRIENTS:
        out[f"{n}_change_pct"] = _pct(o.totals[n], p.totals[n])
    out.update({
        "nutriscore_points_before": o.nutri_score.score, "nutriscore_points_after": p.nutri_score.score,
        "nutriscore_grade_before": o.nutri_score.grade, "nutriscore_grade_after": p.nutri_score.grade,
        "fsa_score_before": o.fsa_score, "fsa_score_after": p.fsa_score,
        "who_score_before": o.who_score, "who_score_after": p.who_score,
        "red_lights_before": sum(v == "high" for v in o.traffic_lights.values()),
        "red_lights_after": sum(v == "high" for v in p.traffic_lights.values()),
        "kcal_per_serving_before": o.per_serving["kcal"], "kcal_per_serving_after": p.per_serving["kcal"],
    })
    return out


def tradeoff_efficiency(result: OptimizationResult) -> float:
    """Goal improvement (%) per percentage point of identity lost."""
    lost = 100.0 * (1.0 - result.preservation)
    return result.improvement / lost if lost > 1e-6 else float("nan")


def culinary_metrics(result: OptimizationResult, knowledge=None) -> dict:
    """Independent, database-derived checks of how much of the dish's character survives."""
    k = knowledge or default_knowledge()
    if k is None:
        return {}

    def items(recipe: Recipe) -> list[tuple[str, float]]:
        return [(i.food.name, i.grams) for i in recipe.ingredients if i.food is not None and i.grams > 1e-9]
    before, after = items(result.recipe), items(result.optimized)
    cuisines = k.cuisines_for(result.recipe.cuisine)
    t0 = k.cuisine_typicality([f for f, _ in before], cuisines)
    t1 = k.cuisine_typicality([f for f, _ in after], cuisines)
    c0 = k.pairing_coherence([f for f, _ in before])
    c1 = k.pairing_coherence([f for f, _ in after])
    return {
        "flavor_retention": k.flavor_retention(before, after),
        "cuisine_typicality_ratio": (t1 / t0) if t0 and t1 is not None else float("nan"),
        "pairing_coherence_change": (c1 - c0) if c0 is not None and c1 is not None else float("nan"),
    }


def evaluate_result(result: OptimizationResult) -> dict:
    """All evaluation metrics of one optimisation result as a flat dict (one table row)."""
    return {
        "recipe": result.recipe.title,
        "goal": result.goal.key,
        "method": result.method,
        "status": result.status,
        **nutrition_metrics(result),
        **preservation_metrics(result),
        **culinary_metrics(result),
        "efficiency": tradeoff_efficiency(result),
        "solve_ms": 1000 * result.solve_seconds,
        "changes": "; ".join(f"{result.recipe.ingredients[c.index].name}: {c.description}"
                             for c in result.changes) or "(none)",
    }


def compare_methods(recipe: Recipe, goal: Goal, settings: OptimizerSettings | None = None,
                    kb: SubstitutionKB | None = None, methods=tuple(METHODS)) -> pd.DataFrame:
    """Run the ILP, greedy and naive methods on one recipe and goal and tabulate the results."""
    kb = kb or default_kb()
    return pd.DataFrame([evaluate_result(optimize(recipe, goal, settings, kb, m)) for m in methods])


def batch_evaluate(recipes: dict, goals=None, settings: OptimizerSettings | None = None,
                   methods=tuple(METHODS), kb: SubstitutionKB | None = None) -> pd.DataFrame:
    """Evaluate every recipe x goal x method combination; one row per run."""
    kb = kb or default_kb()
    goals = goals or list(GOALS.values())
    rows = []
    for recipe in recipes.values():
        for goal in goals:
            for m in methods:
                rows.append(evaluate_result(optimize(recipe, goal, settings, kb, m)))
    return pd.DataFrame(rows)
