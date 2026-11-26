"""Healthy Recipe Optimizer - computational optimisation of recipes for better nutrition.

Modules map to the project deliverables:

* ``analysis``      - D1 recipe nutrition analysis (with ``parser`` and ``nutrition_db``)
* ``substitution``  - D2 healthy ingredient substitution engine
* ``optimizer``     - D3 recipe optimisation (integer linear programming)
* ``evaluation``    - D4 nutritional and recipe-quality evaluation
* ``app.py``        - D5 interactive Streamlit interface (project root)
"""
from .analysis import NutritionReport, analyze_recipe
from .goals import GOALS, Goal, custom_goal
from .nutrition_db import NUTRIENTS, NutritionDB, default_db
from .optimizer import OptimizationResult, OptimizerSettings, optimize, pareto_front
from .parser import Ingredient, parse_ingredient
from .recipe import Recipe, load_sample_recipes, parse_recipe
from .substitution import (SubstitutionKB, default_kb, detect_contexts, identify_problem_ingredients,
                           signature_ingredients, suggest_substitutions)

__all__ = [
    "GOALS", "Goal", "custom_goal", "Ingredient", "NUTRIENTS", "NutritionDB", "NutritionReport",
    "OptimizationResult", "OptimizerSettings", "Recipe", "SubstitutionKB", "analyze_recipe",
    "default_db", "default_kb", "detect_contexts", "identify_problem_ingredients",
    "load_sample_recipes", "optimize", "pareto_front", "parse_ingredient", "parse_recipe",
    "signature_ingredients", "suggest_substitutions",
]
