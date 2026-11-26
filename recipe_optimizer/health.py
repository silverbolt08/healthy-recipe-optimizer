"""Standard healthiness scores used for analysis and evaluation.

* Nutri-Score (2017 algorithm for general foods), computed per 100 g.
* UK FSA front-of-pack traffic lights and the derived FSA score
  (green = 1, amber = 2, red = 3 summed over fat, saturates, sugars, salt;
  4 = healthiest, 12 = least healthy), as used for online recipes by
  Trattner, Elsweiler & Howard (2017).
* A WHO-guideline score: how many of 7 population nutrient-intake goals
  (WHO TRS 916) the recipe's energy profile meets, after Howard et al. (2012).

Scores are computed from the raw-ingredient composition (cooking losses are
ignored), so they are estimates for comparing recipes, not label values.
"""
from __future__ import annotations

from dataclasses import dataclass

_ENERGY_KJ = (335, 670, 1005, 1340, 1675, 2010, 2345, 2680, 3015, 3350)
_SUGARS = (4.5, 9, 13.5, 18, 22.5, 27, 31, 36, 40, 45)
_SAT_FAT = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
_SODIUM = (90, 180, 270, 360, 450, 540, 630, 720, 810, 900)
_FIBRE = (0.9, 1.9, 2.8, 3.7, 4.7)
_PROTEIN = (1.6, 3.2, 4.8, 6.4, 8.0)

NUTRISCORE_COLORS = {"A": "#038141", "B": "#85BB2F", "C": "#FECB02", "D": "#EE8100", "E": "#E63E11"}
LIGHT_COLORS = {"low": "#2e9e4f", "medium": "#f0a30a", "high": "#d64545"}


def _points(value: float, thresholds) -> int:
    return sum(value > t for t in thresholds)


@dataclass
class NutriScore:
    """A Nutri-Score result: points and the A-E grade."""
    score: int
    grade: str
    negative: dict
    positive: dict
    fvl_percent: float


def nutri_score(per100: dict, fvl_percent: float) -> NutriScore:
    """Nutri-Score (2017 general-food rules) from per-100 g values and the fruit/veg/legume/nut share."""
    negative = {
        "energy": _points(per100["kcal"] * 4.184, _ENERGY_KJ),
        "sugars": _points(per100["sugar"], _SUGARS),
        "sat_fat": _points(per100["sat_fat"], _SAT_FAT),
        "sodium": _points(per100["sodium"], _SODIUM),
    }
    fvl_pts = 5 if fvl_percent > 80 else 2 if fvl_percent > 60 else 1 if fvl_percent > 40 else 0
    positive = {
        "fvl": fvl_pts,
        "fiber": _points(per100["fiber"], _FIBRE),
        "protein": _points(per100["protein"], _PROTEIN),
    }
    n = sum(negative.values())
    if n >= 11 and fvl_pts < 5:  # protein is not counted for "very negative" foods
        score = n - positive["fvl"] - positive["fiber"]
    else:
        score = n - sum(positive.values())
    grade = "A" if score <= -1 else "B" if score <= 2 else "C" if score <= 10 else "D" if score <= 18 else "E"
    return NutriScore(score, grade, negative, positive, fvl_percent)


# FSA/DH front-of-pack thresholds per 100 g of food: (low upper bound, high lower bound).
FSA_THRESHOLDS = {
    "fat": (3.0, 17.5),
    "sat_fat": (1.5, 5.0),
    "sugar": (5.0, 22.5),
    "sodium": (120.0, 600.0),   # salt 0.3 g / 1.5 g expressed as sodium (mg)
}


def traffic_lights(per100: dict) -> dict[str, str]:
    """UK FSA front-of-pack traffic light (low/medium/high) for fat, saturates, sugars and salt."""
    lights = {}
    for nutrient, (low, high) in FSA_THRESHOLDS.items():
        v = per100[nutrient]
        lights[nutrient] = "low" if v <= low else "high" if v > high else "medium"
    return lights


def fsa_score(per100: dict) -> int:
    """FSA score from the traffic lights: 4 (all green) to 12 (all red)."""
    points = {"low": 1, "medium": 2, "high": 3}
    return sum(points[c] for c in traffic_lights(per100).values())


# WHO population nutrient-intake goals, expressed against the recipe's energy.
WHO_CRITERIA = (
    ("protein", "Protein 10-15% of energy"),
    ("carbs", "Carbohydrate 55-75% of energy"),
    ("sugar", "Sugars < 10% of energy"),
    ("fat", "Total fat 15-30% of energy"),
    ("sat_fat", "Saturated fat < 10% of energy"),
    ("fiber", "Fibre >= 12.5 g per 1000 kcal"),
    ("sodium", "Sodium <= 1000 mg per 1000 kcal"),
)


def who_checks(totals: dict) -> dict[str, bool]:
    """Which WHO population nutrient goals the recipe meets, criterion by criterion."""
    kcal = totals["kcal"]
    if kcal <= 0:
        return {k: False for k, _ in WHO_CRITERIA}
    pct = lambda grams, factor: 100.0 * grams * factor / kcal  # noqa: E731
    return {
        "protein": 10 <= pct(totals["protein"], 4) <= 15,
        "carbs": 55 <= pct(totals["carbs"], 4) <= 75,
        "sugar": pct(totals["sugar"], 4) < 10,
        "fat": 15 <= pct(totals["fat"], 9) <= 30,
        "sat_fat": pct(totals["sat_fat"], 9) < 10,
        "fiber": totals["fiber"] / kcal * 1000 >= 12.5,
        "sodium": totals["sodium"] / kcal * 1000 <= 1000,
    }


def who_score(totals: dict) -> int:
    """Number of WHO nutrient goals met (0-7, higher is better)."""
    return sum(who_checks(totals).values())
