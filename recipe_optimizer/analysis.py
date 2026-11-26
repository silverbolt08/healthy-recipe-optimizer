"""Deliverable 1 - Recipe Nutrition Analysis Module.

Computes a recipe's nutritional profile (totals, per serving, per 100 g,
% daily value), each ingredient's contribution, the energy split by
macronutrient, and standard healthiness scores.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .health import NutriScore, fsa_score, nutri_score, traffic_lights, who_checks, who_score
from .nutrition_db import DAILY_VALUES, NUTRIENT_LABELS, NUTRIENTS, unit_of
from .recipe import Recipe


@dataclass
class NutritionReport:
    """Nutrition of one recipe: totals, per serving, per 100 g, health scores and contributions."""
    title: str
    servings: int
    total_grams: float
    totals: dict
    per_serving: dict
    per_100g: dict
    percent_dv: dict                 # per serving, % of reference daily value
    energy_split: dict               # % of energy from protein / carbs / fat
    contributions: pd.DataFrame      # one row per ingredient line, absolute amounts
    nutri_score: NutriScore
    traffic_lights: dict
    fsa_score: int
    who_score: int
    who_checks: dict
    fvl_percent: float
    matched_lines: int
    total_lines: int
    matched_mass_pct: float
    unmatched: list = field(default_factory=list)
    estimated: list = field(default_factory=list)

    def summary_frame(self) -> pd.DataFrame:
        """Table of every nutrient: total, per serving, per 100 g and % daily value."""
        rows = []
        for n in NUTRIENTS:
            rows.append({
                "Nutrient": NUTRIENT_LABELS[n],
                "Unit": unit_of(n),
                "Total": self.totals[n],
                "Per serving": self.per_serving[n],
                "Per 100 g": self.per_100g[n],
                "% DV / serving": self.percent_dv[n],
            })
        return pd.DataFrame(rows)

    def shares(self) -> pd.DataFrame:
        """Share (%) of each nutrient's recipe total supplied by each ingredient."""
        df = self.contributions.set_index("Ingredient")[list(NUTRIENTS)]
        totals = df.sum(axis=0).replace(0, float("nan"))
        return (100 * df / totals).fillna(0.0)


def analyze_recipe(recipe: Recipe) -> NutritionReport:
    """Compute the full nutrition report of a parsed recipe (Deliverable 1)."""
    rows = []
    for ing in recipe.ingredients:
        nut = ing.nutrients()
        rows.append({
            "Ingredient": ing.raw,
            "Matched food": ing.food.name if ing.food else "(not found)",
            "Category": ing.food.category if ing.food else "",
            "Grams": ing.grams,
            "Match confidence": ing.match_confidence,
            "Estimated mass": ing.estimated,
            **nut,
        })
    contributions = pd.DataFrame(rows)
    # de-duplicate identical display strings so they can be used as an index
    if contributions["Ingredient"].duplicated().any():
        seen: dict[str, int] = {}
        labels = []
        for label in contributions["Ingredient"]:
            seen[label] = seen.get(label, 0) + 1
            labels.append(label if seen[label] == 1 else f"{label} ({seen[label]})")
        contributions["Ingredient"] = labels

    totals = {n: float(contributions[n].sum()) if len(contributions) else 0.0 for n in NUTRIENTS}
    servings = max(1, recipe.servings)
    total_g = float(sum(i.grams for i in recipe.ingredients))
    per_serving = {n: v / servings for n, v in totals.items()}
    per_100g = {n: (100 * v / total_g if total_g else 0.0) for n, v in totals.items()}
    percent_dv = {n: 100 * per_serving[n] / DAILY_VALUES[n] for n in NUTRIENTS}

    macro_kcal = {"protein": 4 * totals["protein"], "carbs": 4 * totals["carbs"], "fat": 9 * totals["fat"]}
    macro_sum = sum(macro_kcal.values()) or 1.0
    energy_split = {k: 100 * v / macro_sum for k, v in macro_kcal.items()}

    fvl_g = sum(i.grams for i in recipe.ingredients if i.food is not None and i.food.fvl)
    fvl_pct = 100 * fvl_g / total_g if total_g else 0.0
    matched = [i for i in recipe.ingredients if i.food is not None]
    matched_g = sum(i.grams for i in matched)

    return NutritionReport(
        title=recipe.title,
        servings=servings,
        total_grams=total_g,
        totals=totals,
        per_serving=per_serving,
        per_100g=per_100g,
        percent_dv=percent_dv,
        energy_split=energy_split,
        contributions=contributions,
        nutri_score=nutri_score(per_100g, fvl_pct),
        traffic_lights=traffic_lights(per_100g),
        fsa_score=fsa_score(per_100g),
        who_score=who_score(totals),
        who_checks=who_checks(totals),
        fvl_percent=fvl_pct,
        matched_lines=len(matched),
        total_lines=len(recipe.ingredients),
        matched_mass_pct=100 * matched_g / total_g if total_g else 0.0,
        unmatched=[i.raw for i in recipe.ingredients if i.food is None],
        estimated=[i.raw for i in recipe.ingredients if i.estimated],
    )
