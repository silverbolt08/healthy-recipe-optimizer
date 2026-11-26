"""User-selectable nutritional objectives.

A goal is a weighted objective over nutrient totals (positive weight =
minimise, negative weight = maximise) plus optional ratio constraints
relative to the original recipe.  Nutrient totals are normalised by the
original recipe's totals so that "% reduction" is what is traded off.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .nutrition_db import DAILY_VALUES, NUTRIENT_LABELS


@dataclass(frozen=True)
class Goal:
    """A nutritional goal: nutrient weights (positive = reduce) plus optional ratio limits."""
    key: str
    label: str
    description: str
    weights: dict
    min_ratio: dict = field(default_factory=dict)   # nutrient -> minimum fraction of original
    max_ratio: dict = field(default_factory=dict)   # nutrient -> maximum fraction of original
    primary: str = ""                               # headline nutrient for reporting

    @property
    def minimised(self) -> list[str]:
        """Nutrients this goal tries to reduce."""
        return [n for n, w in self.weights.items() if w > 0]

    @property
    def maximised(self) -> list[str]:
        """Nutrients this goal tries to increase."""
        return [n for n, w in self.weights.items() if w < 0]

    def describe_weights(self) -> str:
        """Human-readable summary of the goal's weights and limits."""
        parts = []
        for n, w in self.weights.items():
            parts.append(f"{'minimise' if w > 0 else 'maximise'} {NUTRIENT_LABELS[n].lower()} (w={abs(w):g})")
        return ", ".join(parts)


GOALS: dict[str, Goal] = {
    "low_calorie": Goal(
        "low_calorie", "Low calorie",
        "Minimise energy while keeping at least 85% of the original protein.",
        {"kcal": 1.0}, min_ratio={"protein": 0.85}, primary="kcal"),
    "low_fat": Goal(
        "low_fat", "Low fat",
        "Minimise total fat (and especially saturated fat) without losing protein.",
        {"fat": 0.7, "sat_fat": 0.3}, min_ratio={"protein": 0.85}, primary="fat"),
    "low_sat_fat": Goal(
        "low_sat_fat", "Low saturated fat",
        "Minimise saturated fat - the main dietary driver of LDL cholesterol.",
        {"sat_fat": 1.0}, primary="sat_fat"),
    "low_sugar": Goal(
        "low_sugar", "Low sugar",
        "Minimise sugars without increasing calories.",
        {"sugar": 1.0}, max_ratio={"kcal": 1.0}, primary="sugar"),
    "low_sodium": Goal(
        "low_sodium", "Low sodium",
        "Minimise sodium (salt).",
        {"sodium": 1.0}, primary="sodium"),
    "high_protein": Goal(
        "high_protein", "High protein",
        "Maximise protein with a mild calorie penalty; calories may rise by at most 5%.",
        {"protein": -1.0, "kcal": 0.25}, max_ratio={"kcal": 1.05}, primary="protein"),
    "balanced": Goal(
        "balanced", "Balanced / heart-healthy",
        "Jointly reduce calories, saturated fat, sugar and sodium, and reward fibre.",
        {"kcal": 0.2, "sat_fat": 0.3, "sugar": 0.2, "sodium": 0.3, "fiber": -0.1}, primary=""),
}


def custom_goal(weights: dict, label: str = "Custom") -> Goal:
    """Build a goal from user-chosen nutrient weights (falls back to calories when all are zero)."""
    weights = {n: float(w) for n, w in weights.items() if abs(float(w)) > 1e-9}
    if not weights:
        weights = {"kcal": 1.0}
    return Goal("custom", label, "User-defined weighted objective.", weights)


def denominators(totals: dict, servings: int) -> dict:
    """Normalisers: the original total, floored at 10% of a daily value per serving
    so that nutrients present only in trace amounts do not dominate."""
    return {n: max(abs(totals[n]), 0.1 * DAILY_VALUES[n] * max(1, servings)) for n in DAILY_VALUES}


def goal_score(nutrients: dict, goal: Goal, denom: dict) -> float:
    """Weighted, normalised goal objective of a set of nutrient totals (lower is better)."""
    return sum(w * nutrients[n] / denom[n] for n, w in goal.weights.items())


def goal_improvement(original: dict, new: dict, goal: Goal, denom: dict) -> float:
    """Improvement in the goal objective, in % (positive = better).

    For single-nutrient goals this equals the % reduction (or % increase for
    maximised nutrients) of that nutrient."""
    total_w = sum(abs(w) for w in goal.weights.values()) or 1.0
    return 100.0 * (goal_score(original, goal, denom) - goal_score(new, goal, denom)) / total_w
