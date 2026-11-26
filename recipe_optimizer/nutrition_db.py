"""Ingredient nutrition database: loading, lookup and fuzzy name matching.

Every food carries its composition per 100 g (edible portion) plus the data
needed to turn household measures into grams: the weight of one US cup and,
for countable foods, the weight of one piece (egg, clove, slice, ...).
"""
from __future__ import annotations

import csv
import difflib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

NUTRIENTS = ("kcal", "protein", "carbs", "fat", "sat_fat", "sugar", "fiber", "sodium")
NUTRIENT_LABELS = {
    "kcal": "Calories",
    "protein": "Protein",
    "carbs": "Carbohydrates",
    "fat": "Total fat",
    "sat_fat": "Saturated fat",
    "sugar": "Sugars",
    "fiber": "Fibre",
    "sodium": "Sodium",
}
NUTRIENT_UNITS = {n: "g" for n in NUTRIENTS} | {"kcal": "kcal", "sodium": "mg"}
# Reference daily values (US FDA 2020 label reference values; sugar uses the
# 50 g added-sugar reference as a proxy for total sugars).
DAILY_VALUES = {
    "kcal": 2000.0,
    "protein": 50.0,
    "carbs": 275.0,
    "fat": 78.0,
    "sat_fat": 20.0,
    "sugar": 50.0,
    "fiber": 28.0,
    "sodium": 2300.0,
}
NEGATIVE_NUTRIENTS = ("kcal", "fat", "sat_fat", "sugar", "sodium")
POSITIVE_NUTRIENTS = ("protein", "fiber")

# Words ignored when falling back to fuzzy matching.
DESCRIPTOR_WORDS = {
    "fresh", "chopped", "finely", "roughly", "coarsely", "diced", "minced", "sliced", "thinly",
    "grated", "shredded", "large", "medium", "small", "ripe", "softened", "melted", "cold",
    "warm", "room", "temperature", "organic", "packed", "frozen", "cubed", "peeled", "halved",
    "trimmed", "beaten", "sifted", "heaping", "level", "raw", "uncooked", "about", "plus",
    "more", "taste", "optional", "divided", "and", "or", "of", "the", "a", "for",
}


def unit_of(nutrient: str) -> str:
    """Display unit of a nutrient (kcal, g or mg)."""
    return NUTRIENT_UNITS[nutrient]


def normalize(text: str) -> str:
    """Lower-case, map '&'/'%'/hyphens to spaces and strip punctuation."""
    text = text.lower().replace("&", " and ").replace("’", "'")
    text = re.sub(r"[-/%]", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_IE_PLURALS = {"cookies", "brownies", "smoothies", "veggies", "pies", "calories", "goodies", "sweeties"}


def singularize(word: str) -> str:
    """Very small English singulariser, applied identically to queries and aliases."""
    if len(word) <= 3:
        return word
    if word in _IE_PLURALS:
        return word[:-1]
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("oes", "ches", "shes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def match_key(text: str) -> str:
    """Normalised, singularised form of a name, used for alias matching."""
    return " ".join(singularize(t) for t in normalize(text).split())


def _float_or_none(value: str) -> float | None:
    value = (value or "").strip()
    return float(value) if value else None


@dataclass(frozen=True, eq=False)
class Food:
    """One database food with its composition per 100 g."""

    name: str
    category: str
    per100: dict
    g_per_cup: float | None
    g_per_piece: float | None
    fvl: bool  # counts as fruit / vegetable / legume / nut (Nutri-Score)
    aliases: tuple

    def nutrients(self, grams: float) -> dict[str, float]:
        """Nutrient amounts in the given grams of this food."""
        factor = grams / 100.0
        return {n: self.per100[n] * factor for n in NUTRIENTS}

    def __repr__(self) -> str:  # keep dataclass reprs short
        return f"Food({self.name!r})"


class NutritionDB:
    """Loads ``data/ingredients.csv`` and matches free-text names to foods."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DATA_DIR / "ingredients.csv"
        self.foods: dict[str, Food] = {}
        self._alias: dict[str, str] = {}
        with open(self.path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                name = (row.get("name") or "").strip()
                if not name:
                    continue
                aliases = tuple(a.strip() for a in (row.get("aliases") or "").split("|") if a.strip())
                food = Food(
                    name=name,
                    category=row["category"].strip(),
                    per100={n: float(row[n] or 0) for n in NUTRIENTS},
                    g_per_cup=_float_or_none(row.get("g_per_cup", "")),
                    g_per_piece=_float_or_none(row.get("g_per_piece", "")),
                    fvl=row.get("fvl", "0").strip() == "1",
                    aliases=aliases,
                )
                self.foods[name] = food
                for alias in (name, *aliases):
                    key = match_key(alias)
                    if key:
                        self._alias.setdefault(key, name)

    def __len__(self) -> int:
        return len(self.foods)

    def __iter__(self):
        return iter(self.foods.values())

    def __contains__(self, name: str) -> bool:
        return name in self.foods

    def __getitem__(self, name: str) -> Food:
        return self.foods[name]

    def get(self, name: str) -> Food | None:
        """Food by exact name, or None."""
        return self.foods.get(name)

    def categories(self) -> list[str]:
        """Sorted list of all food groups in the database."""
        return sorted({f.category for f in self.foods.values()})

    def match(self, text: str) -> tuple[Food | None, float]:
        """Match a free-text ingredient name; returns (food, confidence 0-1).

        1. exact alias match (confidence 1.0)
        2. the longest alias contained in the text as whole words, so that
           "finely chopped yellow onion" -> onion and "peanut butter" is not
           matched as "butter" (confidence 0.6-1.0, by coverage)
        3. fuzzy string match on the descriptor-stripped text (0.5)
        """
        key = match_key(text)
        if not key:
            return None, 0.0
        if key in self._alias:
            return self.foods[self._alias[key]], 1.0
        padded = f" {key} "
        best: tuple[str, str] | None = None
        for alias, name in self._alias.items():
            if f" {alias} " in padded and (best is None or len(alias) > len(best[0])):
                best = (alias, name)
        if best:
            return self.foods[best[1]], round(0.6 + 0.4 * len(best[0]) / len(key), 2)
        stripped = " ".join(t for t in key.split() if t not in DESCRIPTOR_WORDS) or key
        close = difflib.get_close_matches(stripped, list(self._alias), n=1, cutoff=0.8)
        if close:
            return self.foods[self._alias[close[0]]], 0.5
        return None, 0.0


@lru_cache(maxsize=1)
def default_db() -> NutritionDB:
    """The shared 164-food database loaded from data/ingredients.csv (cached)."""
    return NutritionDB()
