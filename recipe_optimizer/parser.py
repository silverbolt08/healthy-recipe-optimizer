"""Free-text ingredient-line parser.

Turns lines such as ``"2 1/4 cups all-purpose flour, sifted"`` or
``"1 can (28 oz) crushed tomatoes"`` into :class:`Ingredient` records with a
quantity, a canonical unit, a matched database food and a mass in grams.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from .nutrition_db import NUTRIENTS, Food, NutritionDB, default_db, singularize

UNICODE_FRACTIONS = {
    "½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3",
    "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8", "⅕": "1/5",
}

UNIT_SYNONYMS = {
    "cup": "cup", "cups": "cup", "c": "cup",
    "tablespoon": "tbsp", "tablespoons": "tbsp", "tbsp": "tbsp", "tbsps": "tbsp", "tbs": "tbsp",
    "tbl": "tbsp", "tbls": "tbsp",
    "teaspoon": "tsp", "teaspoons": "tsp", "tsp": "tsp", "tsps": "tsp",
    "ml": "ml", "mls": "ml", "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "g": "g", "gram": "g", "grams": "g", "gm": "g", "gms": "g", "gr": "g",
    "kg": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg",
    "oz": "oz", "ounce": "oz", "ounces": "oz",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    "pinch": "pinch", "pinches": "pinch", "dash": "dash", "dashes": "dash",
    "clove": "clove", "cloves": "clove", "slice": "slice", "slices": "slice",
    "piece": "piece", "pieces": "piece", "pc": "piece", "pcs": "piece",
    "leaf": "leaf", "leaves": "leaf",
    "stick": "stick", "sticks": "stick", "can": "can", "cans": "can", "tin": "can", "tins": "can",
    "jar": "jar", "jars": "jar", "package": "package", "packages": "package", "pkg": "package",
    "packet": "package", "packets": "package",
    "handful": "handful", "handfuls": "handful", "bunch": "bunch", "bunches": "bunch",
    "sprig": "sprig", "sprigs": "sprig", "head": "head", "heads": "head", "inch": "inch", "inches": "inch",
}
VOLUME_CUPS = {
    "cup": 1.0, "tbsp": 1 / 16, "tsp": 1 / 48, "ml": 1 / 236.6, "l": 1000 / 236.6,
    "fl_oz": 1 / 8, "pinch": 1 / 768, "dash": 1 / 384,
}
MASS_G = {"g": 1.0, "kg": 1000.0, "oz": 28.35, "lb": 453.6}
COUNT_UNITS = {"clove", "slice", "piece", "leaf"}
FIXED_G = {
    "stick": 113.0, "can": 400.0, "jar": 400.0, "package": 225.0, "handful": 30.0,
    "bunch": 100.0, "sprig": 1.0, "head": 600.0, "inch": 6.0,
}
UNIT_LABELS = {
    "cup": ("cup", "cups"), "tbsp": ("tbsp", "tbsp"), "tsp": ("tsp", "tsp"), "ml": ("ml", "ml"),
    "l": ("l", "l"), "fl_oz": ("fl oz", "fl oz"), "g": ("g", "g"), "kg": ("kg", "kg"),
    "oz": ("oz", "oz"), "lb": ("lb", "lb"), "pinch": ("pinch", "pinches"), "dash": ("dash", "dashes"),
    "clove": ("clove", "cloves"), "slice": ("slice", "slices"), "piece": ("piece", "pieces"),
    "leaf": ("leaf", "leaves"), "stick": ("stick", "sticks"), "can": ("can", "cans"),
    "jar": ("jar", "jars"), "package": ("package", "packages"), "handful": ("handful", "handfuls"),
    "bunch": ("bunch", "bunches"), "sprig": ("sprig", "sprigs"), "head": ("head", "heads"),
    "inch": ("inch", "inches"),
}
# Default masses (g) for lines with no quantity ("salt to taste").
NO_QUANTITY_GRAMS = {"salt": 1.5, "spice": 0.5, "herb": 2.0, "fat": 5.0, "flavoring": 1.0}

_NUM = r"\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+"
_QTY_RE = re.compile(rf"^\s*(?P<a>{_NUM})(?:\s*(?:-|–|to)\s*(?P<b>{_NUM}))?\s*")
_SIZE_RE = re.compile(
    rf"^\(\s*(?P<n>{_NUM})\s*-?\s*(?P<u>fl\.?\s*oz|fluid\s+ounces?|ounces?|oz|grams?|g|ml|lbs?|pounds?|kg)\.?\s*\w*\s*\)\s*",
    re.I,
)
_UNIT_RE = re.compile(r"^(?P<u>fl\.?\s*oz|fluid\s+ounces?|[A-Za-z]+)\.?(?=[\s,]|$)\s*")
_STRIP_PHRASES = re.compile(
    r"\b(to taste|for garnish|for serving|for frying|for drizzling|for greasing|optional|divided|"
    r"or more|or to taste|as needed|plus more|at room temperature)\b",
    re.I,
)


def _to_float(text: str) -> float:
    text = text.strip()
    if " " in text:
        whole, frac = text.split()
        return float(whole) + float(Fraction(frac))
    return float(Fraction(text)) if "/" in text else float(text)


def _canonical_unit(token: str) -> str | None:
    if token in ("T", "Tbsp", "Tbs"):
        return "tbsp"
    if token == "t":
        return "tsp"
    low = re.sub(r"\s+", " ", token.lower().rstrip("."))
    if low.startswith("fl") and "oz" in low or low.startswith("fluid"):
        return "fl_oz"
    return UNIT_SYNONYMS.get(low)


_NICE_FRACTIONS = [
    (0.0, ""), (1 / 8, "1/8"), (1 / 4, "1/4"), (1 / 3, "1/3"), (3 / 8, "3/8"), (1 / 2, "1/2"),
    (5 / 8, "5/8"), (2 / 3, "2/3"), (3 / 4, "3/4"), (7 / 8, "7/8"), (1.0, ""),
]


def format_number(x: float) -> str:
    """Kitchen-friendly number: 0.333 -> '1/3', 2.5 -> '2 1/2', 12.4 -> '12'."""
    if x <= 0:
        return "0"
    if x < 1 / 16:
        return f"{x:.2f}".rstrip("0").rstrip(".")
    if x >= 10:
        return f"{x:.0f}"
    whole = int(x)
    value, label = min(_NICE_FRACTIONS, key=lambda p: abs(p[0] - (x - whole)))
    if value == 1.0:
        whole += 1
    parts = ([str(whole)] if whole else []) + ([label] if label else [])
    return " ".join(parts) or "0"


def format_measure(qty: float, unit: str | None) -> str:
    """'3/4 cup', '2 cloves', '340 g'; a bare number when there is no unit."""
    if unit is None:
        return format_number(qty)
    if unit in ("g", "ml"):
        return f"{qty:.0f} {unit}"
    singular, plural = UNIT_LABELS.get(unit, (unit, unit))
    return f"{format_number(qty)} {plural if qty > 1.0001 else singular}"


def pluralize(name: str, count: float) -> str:
    """Inflect the last word of ``name`` for ``count`` items ("1 egg", "2 eggs")."""
    words = name.split()
    if not words:
        return name
    last = words[-1]
    singular = singularize(last)
    if count <= 1.0001:
        words[-1] = singular
    elif last == singular:
        words[-1] = last + ("es" if last.endswith(("ch", "sh", "x", "to")) else "s")
    return " ".join(words)


@dataclass
class Ingredient:
    """One parsed recipe line."""

    raw: str
    name: str                       # display name, e.g. "all-purpose flour"
    grams: float
    food: Food | None = None
    quantity: float | None = None
    unit: str | None = None         # canonical unit key
    kind: str = "none"              # volume | mass | count | fixed | none | derived
    cups: float | None = None       # volume in US cups, for volume measures
    match_confidence: float = 0.0
    note: str = ""                  # preparation note, e.g. "softened"
    estimated: bool = False         # True when the mass is a default guess

    @property
    def matched(self) -> bool:
        """True when the line was matched to a food in the database."""
        return self.food is not None

    def nutrients(self) -> dict[str, float]:
        """Nutrient amounts of this ingredient line (zero when unmatched)."""
        if self.food is None:
            return {n: 0.0 for n in NUTRIENTS}
        return self.food.nutrients(self.grams)

    def scaled_text(self, factor: float) -> str:
        """The line re-written with its amount multiplied by ``factor``."""
        if self.quantity is None:
            return f"{self.name}, to taste" + (" (use less)" if factor < 0.999 else "")
        qty = self.quantity * factor
        if self.unit is None:
            return f"{format_number(qty)} {pluralize(self.name, qty)}"
        return f"{format_measure(qty, self.unit)} {self.name}"


def _grams_for(qty, unit, size_g, food):
    """Return (grams, kind, cups, estimated)."""
    if size_g is not None:
        return qty * size_g, "fixed", None, False
    if unit in VOLUME_CUPS:
        cups = qty * VOLUME_CUPS[unit]
        if food is not None and food.g_per_cup:
            return cups * food.g_per_cup, "volume", cups, False
        return cups * 240.0, "volume", cups, True
    if unit in MASS_G:
        return qty * MASS_G[unit], "mass", None, False
    if unit in FIXED_G:
        return qty * FIXED_G[unit], "fixed", None, False
    if food is not None and food.g_per_piece:
        return qty * food.g_per_piece, "count", None, False
    return qty * 100.0, "count", None, True


def parse_ingredient(line: str, db: NutritionDB | None = None) -> Ingredient:
    """Parse one free-text ingredient line into quantity, unit, food and grams."""
    db = db or default_db()
    raw = line.strip()
    text = raw.lstrip("-*•· \t")
    for char, frac in UNICODE_FRACTIONS.items():
        text = re.sub(rf"(\d){char}", rf"\1 {frac}", text).replace(char, frac)

    qty = None
    m = _QTY_RE.match(text)
    if m:
        qty = _to_float(m.group("a"))
        if m.group("b"):
            qty = (qty + _to_float(m.group("b"))) / 2
        text = text[m.end():]

    size = None  # (number, unit) from "(14 oz)"
    unit = None
    for _ in range(2):  # size may come before or after the unit: "1 (14 oz) can" / "1 can (14 oz)"
        sm = _SIZE_RE.match(text)
        if sm and size is None:
            size = (_to_float(sm.group("n")), _canonical_unit(sm.group("u")) or "g")
            text = text[sm.end():]
            continue
        um = _UNIT_RE.match(text) if qty is not None and unit is None else None
        if um and _canonical_unit(um.group("u")):
            unit = _canonical_unit(um.group("u"))
            text = text[um.end():]
            continue
        break
    text = re.sub(r"^of\s+", "", text.strip(), flags=re.I)

    lowered = text.lower()
    to_taste = "to taste" in lowered or "as needed" in lowered
    text = re.sub(r"\([^)]*\)", " ", text)
    name_part, _, note = text.partition(",")
    name = _STRIP_PHRASES.sub(" ", name_part)
    name = re.sub(r"\s+", " ", name).strip(" .;:-")
    if not name:
        name = raw
    note = _STRIP_PHRASES.sub(" ", note).strip(" .;:-")

    food, conf = db.match(name)
    if food is None and note:
        food, conf = db.match(f"{name} {note}")

    size_g = None
    if size is not None:
        n, su = size
        if su in MASS_G:
            size_g = n * MASS_G[su]
        elif su in VOLUME_CUPS:
            size_g = n * VOLUME_CUPS[su] * ((food.g_per_cup if food and food.g_per_cup else 240.0))

    if qty is None:
        category = food.category if food else ""
        grams = NO_QUANTITY_GRAMS.get(category, 10.0)
        return Ingredient(raw, name, grams, food, None, None, "none", None, conf,
                          "to taste" if to_taste else note, True)
    grams, kind, cups, estimated = _grams_for(qty, unit, size_g, food)
    return Ingredient(raw, name, grams, food, qty, unit, kind, cups, conf, note, estimated)
