import math

import pytest

from recipe_optimizer import (GOALS, OptimizerSettings, analyze_recipe, default_db, default_kb,
                              identify_problem_ingredients, load_sample_recipes, optimize, pareto_front,
                              parse_ingredient, parse_recipe, signature_ingredients)
from recipe_optimizer.evaluation import batch_evaluate, preservation_metrics
from recipe_optimizer.health import nutri_score
from recipe_optimizer.parser import format_number

RECIPES = load_sample_recipes()


# ---------------------------------------------------------------- D1: parsing & analysis
@pytest.mark.parametrize("line, food, grams", [
    ("2 1/4 cups all-purpose flour", "all-purpose flour", 281.25),
    ("1 cup butter, softened", "butter", 227),
    ("2 large eggs", "egg", 100),
    ("3 cloves garlic, minced", "garlic", 9),
    ("1 can (28 oz) crushed tomatoes", "canned crushed tomatoes", 28 * 28.35),
    ("700 g boneless skinless chicken thighs", "skinless chicken thigh", 700),
    ("½ cup heavy cream", "heavy cream", 119),
    ("1 1/2 lb ground beef", "ground beef", 1.5 * 453.6),
    ("2 tbsp peanut butter", "peanut butter", 2 * 258 / 16),
    ("1/4 cup unsweetened almond milk", "unsweetened almond milk", 60),
])
def test_parse_lines(line, food, grams):
    ing = parse_ingredient(line)
    assert ing.food is not None and ing.food.name == food
    assert ing.grams == pytest.approx(grams, rel=1e-3)


def test_to_taste_line_gets_small_default():
    ing = parse_ingredient("salt to taste")
    assert ing.food.name == "salt" and ing.quantity is None and ing.estimated and ing.grams < 5


def test_format_number():
    assert format_number(0.75) == "3/4"
    assert format_number(2.5) == "2 1/2"
    assert format_number(1 / 3) == "1/3"
    assert format_number(12.4) == "12"


def test_all_samples_fully_matched():
    for r in RECIPES.values():
        rep = analyze_recipe(r)
        assert rep.matched_lines == rep.total_lines, (r.title, rep.unmatched)


def test_analysis_totals_are_consistent():
    rep = analyze_recipe(RECIPES["chocolate_chip_cookies"])
    assert rep.totals["kcal"] == pytest.approx(rep.contributions["kcal"].sum())
    assert rep.per_serving["kcal"] == pytest.approx(rep.totals["kcal"] / 24)
    # butter: 227 g * 51.4 g/100 g saturated fat
    assert rep.contributions.loc[3, "sat_fat"] == pytest.approx(227 * 0.514, rel=1e-6)
    assert 150 < rep.per_serving["kcal"] < 300


def test_nutri_score_extremes():
    butter = {"kcal": 717, "sugar": 0.1, "sat_fat": 51.4, "sodium": 643, "fiber": 0, "protein": 0.9}
    sugar = {"kcal": 387, "sugar": 100, "sat_fat": 0, "sodium": 1, "fiber": 0, "protein": 0}
    spinach = {"kcal": 23, "sugar": 0.4, "sat_fat": 0.1, "sodium": 79, "fiber": 2.2, "protein": 2.9}
    assert nutri_score(butter, 0).grade == "E"
    assert nutri_score(sugar, 0).score == 14  # 4 energy + 10 sugar points -> grade D
    assert nutri_score(spinach, 100).grade == "A"
    assert nutri_score(spinach, 100).grade == "A"


# ---------------------------------------------------------------- D2: substitution engine
def test_problem_ingredients_for_cookies():
    flagged = {p.food for p in identify_problem_ingredients(RECIPES["chocolate_chip_cookies"], GOALS["low_sat_fat"])}
    assert "butter" in flagged and "semisweet chocolate chips" in flagged
    assert "baking soda" not in flagged


def test_signature_detection():
    r = RECIPES["chocolate_chip_cookies"]
    assert {r.ingredients[i].food.name for i in signature_ingredients(r)} == {"semisweet chocolate chips"}
    r = RECIPES["fudgy_brownies"]
    assert "cocoa powder" in {r.ingredients[i].food.name for i in signature_ingredients(r)}


def test_context_aware_rules():
    kb, db = default_kb(), default_db()
    butter = db["butter"]
    baking = {r.substitute for r in kb.rules_for(butter, {"baking"})}
    cooking = {r.substitute for r in kb.rules_for(butter, {"cooking"})}
    assert "unsweetened applesauce" in baking and "unsweetened applesauce" not in cooking
    assert "olive oil" in cooking and "olive oil" not in baking


# ---------------------------------------------------------------- D3: optimisation
@pytest.mark.parametrize("rid", list(RECIPES))
@pytest.mark.parametrize("gk", list(GOALS))
def test_ilp_respects_constraints(rid, gk):
    settings = OptimizerSettings(min_preservation=0.75, max_changes=3)
    res = optimize(RECIPES[rid], GOALS[gk], settings)
    assert res.status in ("optimal", "relaxed")
    assert len(res.changes) <= 3
    assert res.preservation >= 0.75 - 1e-6
    assert res.improvement >= -1e-6
    for opt in res.changes:  # signature ingredients only get gentle edits
        if opt.index in res.problem.signature:
            assert opt.similarity >= 0.8 - 1e-9


def test_ilp_beats_or_matches_greedy():
    for rid in ("chocolate_chip_cookies", "butter_chicken", "mac_and_cheese"):
        for gk in ("low_calorie", "balanced", "high_protein"):
            ilp = optimize(RECIPES[rid], GOALS[gk], method="ilp")
            greedy = optimize(RECIPES[rid], GOALS[gk], method="greedy")
            obj = lambda r: sum(r.problem.cost(o) for o in r.chosen)  # noqa: E731
            assert obj(ilp) <= obj(greedy) + 1e-9


def test_locked_ingredients_never_change():
    r = RECIPES["butter_chicken"]
    cream = next(i for i, ing in enumerate(r.ingredients) if ing.food.name == "heavy cream")
    res = optimize(r, GOALS["low_calorie"], OptimizerSettings(locked=frozenset({cream})))
    assert res.chosen[cream].kind == "keep"


def test_guards_prevent_trading_fat_for_sugar():
    r = RECIPES["fudgy_brownies"]
    res = optimize(r, GOALS["low_fat"])
    o, p = res.original_report.totals, res.optimized_report.totals
    assert p["sugar"] <= 1.10 * o["sugar"] + 0.005 * 50 * r.servings + 1e-6
    assert p["fat"] < o["fat"]


def test_preservation_one_means_unchanged():
    res = optimize(RECIPES["fettuccine_alfredo"], GOALS["low_calorie"], OptimizerSettings(min_preservation=1.0))
    assert not res.changes and res.improvement == pytest.approx(0)


def test_pareto_front_is_monotone():
    front = pareto_front(RECIPES["chocolate_chip_cookies"], GOALS["low_sugar"])
    eff = front[front["pareto_efficient"]].sort_values("preservation", ascending=False)
    assert eff["improvement"].is_monotonic_increasing
    assert eff["improvement"].iloc[-1] > 50


# ---------------------------------------------------------------- D4: evaluation
def test_preservation_metrics_bounds():
    res = optimize(RECIPES["beef_lasagna"], GOALS["low_fat"])
    pm = preservation_metrics(res)
    for k in ("identity_preservation", "ingredient_jaccard", "mass_cosine", "mass_overlap", "food_group_cosine"):
        assert 0 <= pm[k] <= 1 + 1e-9
    assert pm["n_changes"] == len(res.changes)


def test_batch_evaluation_runs():
    subset = {k: RECIPES[k] for k in ("pancakes", "gajar_halwa")}
    df = batch_evaluate(subset, [GOALS["low_sugar"], GOALS["low_calorie"]])
    assert len(df) == 2 * 2 * 3
    assert not df["goal_improvement_pct"].isna().any()


def test_custom_recipe_end_to_end():
    r = parse_recipe("Creamy pasta", ["8 oz penne", "1 cup heavy cream", "1/2 cup grated parmesan",
                                      "2 tbsp butter", "1/2 tsp salt"], servings=2)
    res = optimize(r, GOALS["low_sat_fat"])
    assert res.optimized_report.totals["sat_fat"] < res.original_report.totals["sat_fat"]
    assert not math.isnan(res.improvement)
