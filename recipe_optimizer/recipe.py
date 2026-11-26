"""Recipe data model and loading of the sample recipe collection."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .nutrition_db import DATA_DIR, NutritionDB, default_db
from .parser import Ingredient, parse_ingredient


@dataclass
class Recipe:
    """A parsed recipe: title, ingredient lines, servings, context, method and cuisine."""
    title: str
    ingredients: list[Ingredient]
    servings: int = 1
    contexts: set[str] = field(default_factory=set)   # {"baking"} or {"cooking"}; empty = auto-detect
    instructions: list[str] = field(default_factory=list)
    cuisine: str = ""
    id: str = ""

    @property
    def total_grams(self) -> float:
        """Total mass of all ingredients in grams."""
        return sum(i.grams for i in self.ingredients)

    def lines(self) -> list[str]:
        """The recipe's ingredient lines as text."""
        return [i.raw for i in self.ingredients]

    def to_markdown(self) -> str:
        """The recipe as a Markdown document (title, ingredients, method)."""
        out = [f"# {self.title}", "", f"Serves {self.servings}", "", "## Ingredients", ""]
        out += [f"- {i.raw}" for i in self.ingredients]
        if self.instructions:
            out += ["", "## Method", ""]
            out += [f"{n}. {step}" for n, step in enumerate(self.instructions, 1)]
        return "\n".join(out) + "\n"


def parse_recipe(
    title: str,
    lines: list[str],
    servings: int = 1,
    contexts: set[str] | str | None = None,
    instructions: list[str] | None = None,
    cuisine: str = "",
    id: str = "",
    db: NutritionDB | None = None,
) -> Recipe:
    """Build a Recipe from a title and free-text ingredient lines."""
    db = db or default_db()
    ingredients = [parse_ingredient(line, db) for line in lines if line and line.strip()]
    if isinstance(contexts, str):
        contexts = {contexts} if contexts and contexts != "auto" else set()
    return Recipe(
        title=title,
        ingredients=ingredients,
        servings=max(1, int(servings)),
        contexts=set(contexts or ()),
        instructions=list(instructions or []),
        cuisine=cuisine,
        id=id,
    )


def load_sample_recipes(path: str | Path | None = None, db: NutritionDB | None = None) -> dict[str, Recipe]:
    """Load the sample recipes from data/recipes.json, keyed by id."""
    path = Path(path) if path else DATA_DIR / "recipes.json"
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    recipes = {}
    for r in data["recipes"]:
        recipes[r["id"]] = parse_recipe(
            r["title"], r["ingredients"], r.get("servings", 1), r.get("context"),
            r.get("instructions"), r.get("cuisine", ""), r["id"], db,
        )
    return recipes
