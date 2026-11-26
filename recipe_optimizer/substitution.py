"""Deliverable 2 - Healthy Ingredient Substitution Engine.

1. Detects the recipe context (baking vs. stove-top/general cooking) and the
   *signature* ingredients that define the dish (e.g. the chocolate in
   chocolate-chip cookies), which must be protected.
2. Identifies the ingredients that drive the nutritionally undesirable part of
   the profile (share of the recipe's calories, saturated fat, sugar, sodium,
   plus FSA "high" density flags).
3. Generates context-aware candidate modifications for every ingredient:
   curated substitutions (knowledge base), amount reductions (category
   policies), and optional data-driven candidates (nutritionally similar foods
   from the same food group that score better on the goal).
4. Ranks candidates by nutritional benefit x culinary similarity.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .goals import GOALS, Goal, denominators, goal_improvement
from .nutrition_db import (DAILY_VALUES, DATA_DIR, NUTRIENT_LABELS, NUTRIENTS, Food, NutritionDB,
                           default_db, normalize, singularize, unit_of)
from .parser import Ingredient, format_measure, format_number, pluralize
from .recipe import Recipe

SUB_FRACTIONS = (0.25, 0.5, 1.0)
# How a substitution's culinary similarity is scored:
#   expert - the curated rule's hand-assigned score only;
#   data   - the database-derived score (flavor, context, pairing, cuisine; knowledge.py);
#   hybrid - the mean of the two (falls back to the expert score when the databases have no data).
SIMILARITY_MODELS = {"expert": "Expert rules only", "hybrid": "Expert + database evidence",
                     "data": "Database evidence only"}
SIGNATURE_MIN_SIMILARITY = 0.8
SIGNATURE_MAX_REDUCTION = 0.25

BAKING_WORDS = {"cake", "cookie", "muffin", "bread", "brownie", "pie", "tart", "scone", "biscuit",
                "cupcake", "loaf", "pastry", "pancake", "waffle", "blondie", "crumble", "cobbler"}
TITLE_STOPWORDS = {"and", "with", "the", "a", "of", "in", "classic", "easy", "best", "homemade",
                   "creamy", "style", "fudgy", "fluffy", "quick", "simple", "healthy", "my", "baked",
                   "crispy", "spicy", "s"}
SIGNATURE_EXCLUDED = {"salt", "spice", "herb", "leavening", "liquid", "broth", "flavoring"}
# Food groups that may exchange members in data-driven (exploratory) candidates.
EXPLORE_GROUPS = {
    "fat": "fat", "cream": "cream", "dairy": "dairy", "dairy_alt": "dairy", "cheese": "cheese",
    "grain": "grain", "bread": "bread", "meat": "protein", "poultry": "protein", "seafood": "protein",
    "plant_protein": "protein", "chocolate": "chocolate", "flour": "flour", "condiment": "condiment",
    "sauce": "sauce", "nut": "nut", "sweetener": "sweetener", "sweetener_alt": "sweetener",
}
# FSA "high" per 100 g (kcal: a common energy-dense cut-off).
HIGH_PER_100G = {"kcal": 400.0, "fat": 17.5, "sat_fat": 5.0, "sugar": 22.5, "sodium": 600.0}


@dataclass(frozen=True)
class SubstitutionRule:
    """A curated (or data-driven) swap: substitute, ratio, contexts, similarity and max fraction."""
    original: str
    substitute: str
    ratio: float
    contexts: tuple
    similarity: float
    max_fraction: float = 1.0
    basis: str = "measure"         # "measure" (same volume/count) or "mass"
    note: str = ""
    source: str = "curated"        # curated | data-driven

    def applies(self, contexts: set[str]) -> bool:
        """True when the rule is allowed in one of the given cooking contexts."""
        return "any" in self.contexts or bool(set(self.contexts) & contexts)


@dataclass(frozen=True)
class ReductionPolicy:
    """How much a food group may be reduced in each context, and the identity penalty."""
    category: str
    levels: dict                   # context -> tuple of reduction fractions
    penalty: float
    note: str = ""

    def levels_for(self, contexts: set[str]) -> list[float]:
        """Allowed reduction levels for the given cooking contexts."""
        out = set()
        for c in contexts:
            out.update(self.levels.get(c, ()))
        return sorted(out)


class SubstitutionKB:
    """The curated substitution knowledge base plus data-driven candidate search."""

    def __init__(self, db: NutritionDB | None = None, path: str | Path | None = None):
        self.db = db or default_db()
        path = Path(path) if path else DATA_DIR / "substitutions.json"
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.rules: list[SubstitutionRule] = []
        for r in data["rules"]:
            originals = r["original"] if isinstance(r["original"], list) else [r["original"]]
            for orig in originals:
                if orig not in self.db or r["substitute"] not in self.db:
                    raise KeyError(f"substitution rule references unknown food: {orig} -> {r['substitute']}")
                self.rules.append(SubstitutionRule(
                    original=orig, substitute=r["substitute"], ratio=float(r["ratio"]),
                    contexts=tuple(r.get("contexts", ["any"])), similarity=float(r["similarity"]),
                    max_fraction=float(r.get("max_fraction", 1.0)), basis=r.get("basis", "measure"),
                    note=r.get("note", ""),
                ))
        self.reductions = {
            cat: ReductionPolicy(cat, {c: tuple(v) for c, v in p.items() if c in ("baking", "cooking")},
                                 float(p.get("penalty", 0.6)), p.get("note", ""))
            for cat, p in data.get("reductions", {}).items() if not cat.startswith("_")
        }
        self.title_expansions = {k: v for k, v in data.get("title_expansions", {}).items()
                                 if not k.startswith("_")}
        self._profiles = self._build_profiles()

    # ---- lookups -------------------------------------------------------
    def rules_for(self, food: Food, contexts: set[str]) -> list[SubstitutionRule]:
        """Curated substitution rules for a food that apply in the given contexts."""
        return [r for r in self.rules if r.original == food.name and r.applies(contexts)]

    def reduction_policy(self, food: Food) -> ReductionPolicy | None:
        """Reduction policy of the food's group, or None."""
        return self.reductions.get(food.category)

    # ---- data-driven candidates -----------------------------------------
    def _build_profiles(self) -> dict[str, np.ndarray]:
        names = list(self.db.foods)
        mat = np.array([[self.db[n].per100[k] for k in NUTRIENTS] for n in names], dtype=float)
        mat = np.log1p(mat)                       # compress sodium / kcal scale differences
        mat = (mat - mat.mean(axis=0)) / (mat.std(axis=0) + 1e-9)
        return {n: mat[i] for i, n in enumerate(names)}

    def profile_similarity(self, a: Food, b: Food) -> float:
        """Cosine similarity of two foods' z-scored log nutrient profiles."""
        va, vb = self._profiles[a.name], self._profiles[b.name]
        return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))

    def exploratory_rules(self, food: Food, goal: Goal, k: int = 2, knowledge=None) -> list[SubstitutionRule]:
        """Same-food-group foods with a better per-100 g goal score, flagged as not culinary-validated.

        With ``knowledge`` candidates are ranked by database evidence (flavor-descriptor and
        recipe-usage similarity from FlavorDB / CulinaryDB); without it, by nutrient-profile cosine."""
        group = EXPLORE_GROUPS.get(food.category)
        if group is None:
            return []
        curated = {r.substitute for r in self.rules if r.original == food.name}

        def score(f: Food) -> float:
            return sum(w * f.per100[n] / DAILY_VALUES[n] for n, w in goal.weights.items())

        base = score(food)
        out = []
        for cand in self.db:
            if cand is food or cand.name in curated or EXPLORE_GROUPS.get(cand.category) != group:
                continue
            gain = base - score(cand)
            if gain <= 0.15 * abs(base) + 1e-9:
                continue
            if knowledge is not None:
                parts = [v for v in (knowledge.flavor_similarity(food.name, cand.name),
                                     knowledge.context_similarity(food.name, cand.name)) if v is not None]
                if not parts:
                    continue
                data = sum(parts) / len(parts)
                sim = round(0.2 + 0.6 * data, 2)
                why = f"flavor/usage similarity {data:.2f} from FlavorDB and CulinaryDB"
            else:
                cos = self.profile_similarity(food, cand)
                sim = round(0.35 + 0.4 * (cos + 1) / 2, 2)
                why = f"nutrient-profile cosine similarity {cos:.2f}"
            out.append(SubstitutionRule(
                original=food.name, substitute=cand.name, ratio=1.0, contexts=("any",),
                similarity=sim, max_fraction=0.5, basis="mass", source="data-driven",
                note=(f"Data-driven candidate from the same food group ({group}); {why}. "
                      "Not culinary-validated - check before cooking."),
            ))
        out.sort(key=lambda r: -r.similarity)
        return out[:k]


# ---------------------------------------------------------------------------
# Recipe context and identity
# ---------------------------------------------------------------------------
def detect_contexts(recipe: Recipe) -> set[str]:
    """{"baking"} or {"cooking"}; an explicit recipe context wins."""
    if recipe.contexts:
        return set(recipe.contexts)
    cats = {i.food.category for i in recipe.ingredients if i.food}
    title = {singularize(t) for t in normalize(recipe.title).split()}
    steps = " ".join(recipe.instructions).lower()
    baking = (
        ("leavening" in cats and "flour" in cats)
        or bool(title & BAKING_WORDS)
        or ("flour" in cats and "sweetener" in cats and ("bake" in steps or "oven" in steps))
    )
    return {"baking"} if baking else {"cooking"}


def signature_ingredients(recipe: Recipe, kb: SubstitutionKB | None = None) -> set[int]:
    """Indices of ingredients named (directly or via a dish word) in the title."""
    kb = kb or default_kb()
    title = {singularize(t) for t in normalize(recipe.title).split()} - TITLE_STOPWORDS
    for word in list(title):
        for extra in kb.title_expansions.get(word, []):
            title.add(singularize(extra))
    sig = set()
    for idx, ing in enumerate(recipe.ingredients):
        if ing.food is None or ing.food.category in SIGNATURE_EXCLUDED:
            continue
        tokens = {singularize(t) for t in normalize(f"{ing.name} {ing.food.name}").split()}
        if tokens & title:
            sig.add(idx)
    return sig


def ingredient_weights(recipe: Recipe, signature: set[int]) -> list[float]:
    """Importance of each ingredient to the dish's identity (sums to 1).

    Half by mass share, half uniform (so small flavour ingredients still
    matter), tripled for signature ingredients."""
    n = len(recipe.ingredients)
    if n == 0:
        return []
    total = sum(i.grams for i in recipe.ingredients) or 1.0
    w = [0.5 * i.grams / total + 0.5 / n for i in recipe.ingredients]
    w = [x * (3.0 if k in signature else 1.0) for k, x in enumerate(w)]
    s = sum(w)
    return [x / s for x in w]


# ---------------------------------------------------------------------------
# Problem-ingredient identification
# ---------------------------------------------------------------------------
@dataclass
class ProblemIngredient:
    """An ingredient flagged as hurting the goal, with its impact and readable reasons."""
    index: int
    name: str
    food: str
    impact: float                   # 0-1, goal-weighted share of what the goal penalises
    shares: dict                    # nutrient -> % of the recipe total
    high_density: list              # nutrients above FSA "high" per 100 g
    reasons: list


def identify_problem_ingredients(recipe: Recipe, goal: Goal | None = None,
                                 threshold: float = 0.10) -> list[ProblemIngredient]:
    """Flag the ingredients that drive the goal's targeted nutrients (Deliverable 2)."""
    goal = goal or GOALS["balanced"]
    nuts = [i.nutrients() for i in recipe.ingredients]
    totals = {n: sum(x[n] for x in nuts) for n in NUTRIENTS}

    def share(k: int, n: str) -> float:
        return nuts[k][n] / totals[n] if totals[n] > 0 else 0.0

    total_w = sum(abs(w) for w in goal.weights.values()) or 1.0
    targeted = set(goal.minimised) | ({"kcal"} if goal.maximised else set())
    out = []
    for k, ing in enumerate(recipe.ingredients):
        if ing.food is None:
            continue
        impact = 0.0
        for n, w in goal.weights.items():
            if w > 0:
                impact += w * share(k, n)
            else:  # maximised nutrient: penalise energy that brings little of it
                impact += -w * max(0.0, share(k, "kcal") - share(k, n))
        impact /= total_w
        high = [n for n, lim in HIGH_PER_100G.items() if ing.food.per100[n] > lim]
        reasons = []
        for n in sorted(targeted, key=lambda n: -share(k, n)):
            s = share(k, n)
            if s >= 0.10:
                flag = " - high" if n in high else ""
                reasons.append(f"Supplies {100 * s:.0f}% of the recipe's {NUTRIENT_LABELS[n].lower()} "
                               f"({ing.food.per100[n]:g} {unit_of(n)}/100 g{flag})")
        for n in goal.maximised:
            if share(k, "kcal") - share(k, n) >= 0.10:
                reasons.append(f"Brings {100 * share(k, 'kcal'):.0f}% of the calories but only "
                               f"{100 * share(k, n):.0f}% of the {NUTRIENT_LABELS[n].lower()}")
        dense_flag = any(n in high and share(k, n) >= 0.10 for n in targeted)
        if impact >= threshold or dense_flag:
            out.append(ProblemIngredient(k, ing.raw, ing.food.name, impact,
                                         {n: 100 * share(k, n) for n in NUTRIENTS}, high, reasons))
    out.sort(key=lambda p: -p.impact)
    return out


# ---------------------------------------------------------------------------
# Candidate modifications (options)
# ---------------------------------------------------------------------------
@dataclass
class Component:
    """One food in an option, with its grams and display text."""
    food: Food | None
    grams: float
    text: str
    role: str                       # original | substitute


@dataclass
class Option:
    """One candidate edit of an ingredient (keep, reduce or substitute) with its nutrients and similarity."""
    index: int
    kind: str                       # keep | reduce | substitute
    components: list
    similarity: float
    description: str
    rule: SubstitutionRule | None = None
    fraction: float = 0.0           # share of the original replaced
    reduction: float = 0.0          # share of the original removed
    note: str = ""
    source: str = ""
    nutrients: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)   # data-driven similarity components (knowledge.py)

    def __post_init__(self):
        if not self.nutrients:
            tot = {n: 0.0 for n in NUTRIENTS}
            for c in self.components:
                if c.food is not None:
                    for n, v in c.food.nutrients(c.grams).items():
                        tot[n] += v
            self.nutrients = tot

    @property
    def grams(self) -> float:
        """Total grams of this option."""
        return sum(c.grams for c in self.components)

    @property
    def text(self) -> str:
        """Display text of the option's ingredient line(s)."""
        return " + ".join(c.text for c in self.components) if self.components else "(omitted)"


def _keep(idx: int, ing: Ingredient) -> Option:
    return Option(idx, "keep", [Component(ing.food, ing.grams, ing.raw, "original")], 1.0, "Keep as is")


def _substitute_amount(ing: Ingredient, sub: Food, f: float, rule: SubstitutionRule):
    """(grams, display text, effective fraction) for replacing fraction f of ``ing``."""
    if ing.quantity is None:
        return f * rule.ratio * ing.grams, f"{sub.name}, to taste", f
    if rule.basis == "measure" and ing.kind == "volume" and sub.g_per_cup and ing.cups:
        grams = f * rule.ratio * ing.cups * sub.g_per_cup
        return grams, f"{format_measure(f * rule.ratio * ing.quantity, ing.unit)} {sub.name}", f
    if rule.basis == "measure" and ing.kind == "count" and sub.g_per_piece:
        n_rep = int(f * ing.quantity + 0.5) if ing.quantity >= 1 else f * ing.quantity
        if n_rep <= 0:
            return None
        f_eff = n_rep / ing.quantity
        if f_eff > rule.max_fraction + 1e-9:
            return None
        n_sub = n_rep * rule.ratio
        unit = ing.unit if ing.unit in ("slice", "piece", "leaf") else None
        text = (f"{format_measure(n_sub, unit)} {sub.name}" if unit
                else f"{format_number(n_sub)} {pluralize(sub.name, n_sub)}")
        return n_sub * sub.g_per_piece, text, f_eff
    grams = f * rule.ratio * ing.grams
    if ing.kind == "mass":
        return grams, f"{format_measure(f * rule.ratio * ing.quantity, ing.unit)} {sub.name}", f
    return grams, f"{grams:.0f} g {sub.name}", f


def rule_similarity(rule: SubstitutionRule, evidence: dict, model: str) -> float:
    """Similarity of a swap under the chosen model: expert, data or their 50/50 hybrid."""
    data = evidence.get("data_similarity")
    if model == "expert" or data is None:
        return rule.similarity
    if model == "data":
        return float(data)
    return 0.5 * rule.similarity + 0.5 * float(data)


def generate_options(recipe: Recipe, idx: int, contexts: set[str], kb: SubstitutionKB,
                     goal: Goal | None = None, signature: bool = False, locked: bool = False,
                     explore: bool = False, knowledge=None, similarity_model: str = "expert") -> list[Option]:
    """All candidate modifications of ingredient ``idx`` (the first is always 'keep').

    With ``knowledge`` (a CulinaryKnowledge) each substitution also gets database evidence:
    flavor and usage similarity, fit with this recipe's other ingredients and with its cuisine."""
    ing = recipe.ingredients[idx]
    options = [_keep(idx, ing)]
    if locked or ing.food is None:
        return options
    seen = set()

    policy = kb.reduction_policy(ing.food)
    if policy is not None:
        for r in policy.levels_for(contexts):
            if signature and r > SIGNATURE_MAX_REDUCTION + 1e-9:
                continue
            comps = ([] if r >= 0.999 else
                     [Component(ing.food, ing.grams * (1 - r), ing.scaled_text(1 - r), "original")])
            label = "Omit" if r >= 0.999 else f"Use {100 * r:.0f}% less"
            options.append(Option(idx, "reduce", comps, 1 - r * policy.penalty, label,
                                  reduction=r, note=policy.note, source="reduction policy"))

    rules = kb.rules_for(ing.food, contexts)
    if explore and goal is not None:
        rules = rules + kb.exploratory_rules(ing.food, goal, knowledge=knowledge)
    partners = [o.food.name for j, o in enumerate(recipe.ingredients) if j != idx and o.food is not None]
    cuisines = knowledge.cuisines_for(recipe.cuisine) if knowledge is not None else []
    for rule in rules:
        evidence = (knowledge.substitution_evidence(ing.food.name, rule.substitute, partners, cuisines)
                    if knowledge is not None else {})
        sim = rule_similarity(rule, evidence, similarity_model)
        if signature and sim < SIGNATURE_MIN_SIMILARITY:
            continue
        sub = kb.db[rule.substitute]
        for f in SUB_FRACTIONS:
            if f > rule.max_fraction + 1e-9:
                continue
            amount = _substitute_amount(ing, sub, f, rule)
            if amount is None:
                continue
            grams, text, f_eff = amount
            key = (rule.substitute, round(f_eff, 3))
            if key in seen:
                continue
            seen.add(key)
            comps = []
            if f_eff < 0.999:
                comps.append(Component(ing.food, ing.grams * (1 - f_eff), ing.scaled_text(1 - f_eff), "original"))
            comps.append(Component(sub, grams, text, "substitute"))
            label = (f"Replace with {sub.name}" if f_eff >= 0.999
                     else f"Replace {format_number(f_eff)} with {sub.name}")
            options.append(Option(idx, "substitute", comps, 1 - f_eff * (1 - sim), label,
                                  rule=rule, fraction=f_eff, note=rule.note, source=rule.source,
                                  evidence={**evidence, "expert_similarity": rule.similarity,
                                            "used_similarity": sim} if evidence else {}))
    return options


# ---------------------------------------------------------------------------
# Ranked suggestions for the problem ingredients
# ---------------------------------------------------------------------------
@dataclass
class Suggestion:
    """A single ranked swap suggestion: the option, its goal improvement and score."""
    problem: ProblemIngredient
    option: Option
    improvement: float              # goal improvement (%) if applied alone
    delta_per_serving: dict
    score: float                    # improvement x similarity


def suggest_substitutions(recipe: Recipe, goal: Goal, kb: SubstitutionKB | None = None,
                          top_k: int = 3, explore: bool = False,
                          signature: set[int] | None = None, knowledge=None,
                          similarity_model: str = "expert") -> list[Suggestion]:
    """Rank single swaps for each problem ingredient by improvement x similarity."""
    kb = kb or default_kb()
    contexts = detect_contexts(recipe)
    signature = signature_ingredients(recipe, kb) if signature is None else signature
    nuts = [i.nutrients() for i in recipe.ingredients]
    totals = {n: sum(x[n] for x in nuts) for n in NUTRIENTS}
    denom = denominators(totals, recipe.servings)
    out = []
    for prob in identify_problem_ingredients(recipe, goal):
        opts = generate_options(recipe, prob.index, contexts, kb, goal,
                                signature=prob.index in signature, explore=explore,
                                knowledge=knowledge, similarity_model=similarity_model)
        cands = []
        for opt in opts[1:]:
            new = {n: totals[n] - nuts[prob.index][n] + opt.nutrients[n] for n in NUTRIENTS}
            imp = goal_improvement(totals, new, goal, denom)
            if imp <= 0.05:
                continue
            delta = {n: (opt.nutrients[n] - nuts[prob.index][n]) / recipe.servings for n in NUTRIENTS}
            cands.append(Suggestion(prob, opt, imp, delta, imp * opt.similarity))
        best: dict = {}  # best fraction per substitute, so suggestions are diverse
        for c in cands:
            key = c.option.rule.substitute if c.option.rule else "reduce"
            if key not in best or c.score > best[key].score:
                best[key] = c
        out.extend(sorted(best.values(), key=lambda c: -c.score)[:top_k])
    return out


_KB_CACHE: dict = {}


def default_kb() -> SubstitutionKB:
    """The shared substitution knowledge base loaded from data/substitutions.json (cached)."""
    if "kb" not in _KB_CACHE:
        _KB_CACHE["kb"] = SubstitutionKB()
    return _KB_CACHE["kb"]

