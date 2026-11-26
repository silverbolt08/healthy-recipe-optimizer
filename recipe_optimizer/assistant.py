"""Natural-language assistant on top of the optimizer, powered by the Gemini API.

The user describes what they want in plain words ("make my butter chicken lighter
but keep it creamy"). Gemini decides which of the tool functions below to call and
with which arguments; the functions run the project's own analysis, substitution
and ILP code and return JSON-style dicts. Gemini then explains the result.

The model never computes nutrition itself: every number it reports comes from a
tool result, so answers are traceable to the same engine the app and the
evaluation use.

Configuration (read from the environment or a `.env` file in the project root):
    GEMINI_API_KEY   required
    GEMINI_MODEL     optional, defaults to DEFAULT_MODEL
"""

import contextvars
import functools
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .analysis import analyze_recipe as _analyze_recipe
from .goals import GOALS, Goal, custom_goal
from .knowledge import default_knowledge
from .nutrition_db import NUTRIENT_LABELS, NUTRIENTS, unit_of
from .optimizer import METHODS, OptimizerSettings, optimize, pareto_front
from .recipe import Recipe, load_sample_recipes, parse_recipe
from .substitution import identify_problem_ingredients, signature_ingredients, suggest_substitutions

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "gemini-2.5-flash"
MAX_TOOL_CALLS = 10
RETRY_STATUS = {429, 500, 502, 503, 504}   # overloaded or rate-limited: worth trying again
RETRY_DELAYS = (2.0, 5.0, 10.0)            # seconds to wait before each retry

SYSTEM_PROMPT = """You are the assistant inside the Healthy Recipe Optimizer, a coursework tool that makes
recipes healthier while keeping them recognisable.

How to work:
- Turn the user's plain-language wishes into tool calls. Map them to a goal: low_calorie, low_fat,
  low_sat_fat, low_sugar, low_sodium, high_protein or balanced. When the user mixes several aims
  ("less sugar and more protein"), use custom_weights instead (positive = reduce, negative = increase).
- "Keep it authentic", "don't change it too much" -> raise min_preservation (0.85-0.95) and/or lower
  max_changes. "Go as healthy as possible" -> lower min_preservation (0.6) and allow more changes.
- Ingredients the user wants untouched go in keep_unchanged.
- If the user refers to "this recipe" or "my recipe", use the recipe described in the app context.
  A recipe the user pastes or describes goes in `ingredients`, one line per ingredient with amounts.
- Every number you state (calories, grams, scores, percentages) must come from a tool result.
  Never estimate nutrition yourself. If a tool returns an error, say so and fix the call.
- Explain the changes the optimizer chose and why, in cooking terms. Keep answers short: a sentence
  of summary, the changes as a list, then the before/after numbers that matter for the user's goal.
- Each change comes with database evidence (FlavorDB flavor similarity, CulinaryDB usage similarity,
  pairing with the other ingredients and cuisine fit). Use it to explain why a swap keeps the dish's
  character, and ingredient_profile for questions about one ingredient's flavor, cuisines or health
  literature. DietRx associations describe published literature, not proof of benefit or harm.
- You do not give medical advice. For medical diets, suggest a dietitian.
"""

NUTRIENT_ALIASES = {
    "kcal": "kcal", "calorie": "kcal", "calories": "kcal", "energy": "kcal",
    "protein": "protein", "carb": "carbs", "carbs": "carbs", "carbohydrate": "carbs", "carbohydrates": "carbs",
    "fat": "fat", "total_fat": "fat", "sat_fat": "sat_fat", "saturated_fat": "sat_fat", "saturates": "sat_fat",
    "sugar": "sugar", "sugars": "sugar", "fiber": "fiber", "fibre": "fiber", "sodium": "sodium", "salt": "sodium",
}

# Tool calls made during the current assistant turn, for display in the app.
_CALL_LOG: contextvars.ContextVar[list | None] = contextvars.ContextVar("recipe_tool_calls", default=None)


@dataclass
class ToolCall:
    """One tool call made by Gemini during a turn: tool name, arguments and result."""
    name: str
    args: dict
    result: dict


@dataclass
class AssistantReply:
    """The assistant's answer text plus the tool calls behind it."""
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class AssistantConfigError(RuntimeError):
    """Raised when the Gemini API key or SDK is missing."""


# ---------------------------------------------------------------------------
# Helpers shared by the tools
# ---------------------------------------------------------------------------
_SAMPLES: dict[str, Recipe] = {}


def _samples() -> dict[str, Recipe]:
    if not _SAMPLES:
        _SAMPLES.update(load_sample_recipes())
    return _SAMPLES


def _resolve_recipe(recipe_id: str, ingredients: list[str] | None, servings: int, title: str) -> Recipe:
    lines = [ln for ln in (ingredients or []) if ln and ln.strip()]
    if lines:
        return parse_recipe(title or "Custom recipe", lines, servings=max(1, int(servings or 4)))
    samples = _samples()
    key = (recipe_id or "").strip()
    if key in samples:
        base = samples[key]
    else:
        match = [r for r in samples.values() if key and key.lower() in r.title.lower()]
        if not match:
            raise ValueError(f"Unknown recipe {recipe_id!r}. Call list_sample_recipes for valid ids, "
                             "or pass the recipe as ingredient lines.")
        base = match[0]
    if servings and int(servings) != base.servings:
        return parse_recipe(base.title, base.lines(), int(servings), base.contexts, base.instructions,
                            base.cuisine, base.id)
    return base


def _resolve_goal(goal: str, custom_weights: str) -> Goal:
    if custom_weights and custom_weights.strip():
        weights = {}
        for part in custom_weights.replace(";", ",").split(","):
            if not part.strip():
                continue
            if "=" not in part and ":" not in part:
                raise ValueError(f"Bad weight {part!r}; use the form 'sugar=1, protein=-1'.")
            name, value = part.replace(":", "=").split("=", 1)
            n = NUTRIENT_ALIASES.get(name.strip().lower().replace(" ", "_"))
            if n is None:
                raise ValueError(f"Unknown nutrient {name.strip()!r}; use one of {sorted(set(NUTRIENT_ALIASES))}.")
            weights[n] = float(value)
        return custom_goal(weights, "Custom (assistant)")
    key = (goal or "balanced").strip().lower()
    if key not in GOALS:
        raise ValueError(f"Unknown goal {goal!r}; choose from {list(GOALS)} or pass custom_weights.")
    return GOALS[key]


def _per_serving(report) -> dict:
    return {f"{NUTRIENT_LABELS[n]} ({unit_of(n)})": round(report.per_serving[n], 1) for n in NUTRIENTS}


def _scores(report) -> dict:
    return {
        "nutri_score_grade": report.nutri_score.grade,
        "nutri_score_points": report.nutri_score.score,
        "fsa_traffic_lights": report.traffic_lights,
        "fsa_score (4 best - 12 worst)": report.fsa_score,
        "who_score (0-7, higher is better)": report.who_score,
    }


def _ingredient_indices(recipe: Recipe, names: list[str] | None) -> tuple[frozenset, list[str]]:
    idx, missing = set(), []
    for name in names or []:
        q = name.strip().lower()
        hits = [i for i, ing in enumerate(recipe.ingredients)
                if q and (q in ing.raw.lower() or (ing.food and q in ing.food.name.lower()))]
        idx.update(hits)
        if not hits:
            missing.append(name)
    return frozenset(idx), missing


def _plain(value):
    """Convert numpy scalars and tuples so results serialise to JSON for the API."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    return value


def _tool(fn):
    """Log each call for the UI and turn exceptions into an error result the model can read."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            result = _plain(fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - reported back to the model, not swallowed
            result = {"error": str(exc)}
        log = _CALL_LOG.get()
        if log is not None:
            log.append(ToolCall(fn.__name__, dict(kwargs), result))
        return result
    return wrapper


# ---------------------------------------------------------------------------
# Tools exposed to the model
# ---------------------------------------------------------------------------
@_tool
def list_sample_recipes() -> dict:
    """List the sample recipes built into the app, with their ids, cuisine and servings.

    Use the id as recipe_id in the other tools.
    """
    return {"recipes": [{"recipe_id": k, "title": r.title, "cuisine": r.cuisine, "servings": r.servings,
                         "ingredients": len(r.ingredients)} for k, r in _samples().items()]}


@_tool
def list_goals() -> dict:
    """List the built-in nutritional goals with their descriptions and nutrient weights."""
    return {"goals": [{"goal": k, "label": g.label, "description": g.description, "weights": g.weights}
                      for k, g in GOALS.items()],
            "custom_weights_format": "comma-separated nutrient=weight pairs, positive = reduce, negative = "
                                     "increase, e.g. 'sugar=1, sat_fat=0.5, protein=-0.5'",
            "nutrients": list(NUTRIENTS)}


@_tool
def analyze_recipe(recipe_id: str = "", ingredients: list[str] | None = None, servings: int = 4,
                   title: str = "", goal: str = "balanced") -> dict:
    """Compute the nutrition profile of a recipe and flag the ingredients that hurt it.

    Give either recipe_id (a sample recipe) or ingredients (one line per ingredient, with amounts,
    e.g. "2 cups flour"). Returns per-serving nutrients, % daily value, Nutri-Score, FSA traffic
    lights, WHO score, how each line was matched, and the problem ingredients for the given goal.

    Args:
        recipe_id: Id of a sample recipe (see list_sample_recipes). Leave empty when passing ingredients.
        ingredients: Ingredient lines for a custom recipe.
        servings: Number of servings (custom recipes, or to rescale a sample).
        title: Title of a custom recipe; it is used to detect the dish's signature ingredients.
        goal: Goal used to flag problem ingredients (see list_goals).
    """
    recipe = _resolve_recipe(recipe_id, ingredients, servings, title)
    rep = _analyze_recipe(recipe)
    problems = identify_problem_ingredients(recipe, _resolve_goal(goal, ""))
    sig = signature_ingredients(recipe)
    return {
        "title": recipe.title, "servings": recipe.servings,
        "per_serving": _per_serving(rep),
        "percent_daily_value_per_serving": {NUTRIENT_LABELS[n]: round(rep.percent_dv[n]) for n in NUTRIENTS},
        **_scores(rep),
        "ingredients": [{"line": ing.raw, "matched_food": ing.food.name if ing.food else None,
                         "grams": round(ing.grams, 1), "signature": i in sig}
                        for i, ing in enumerate(recipe.ingredients)],
        "unmatched_lines (counted as zero)": rep.unmatched,
        "problem_ingredients": [{"line": p.name, "reasons": p.reasons} for p in problems],
    }


@_tool
def optimize_recipe(recipe_id: str = "", ingredients: list[str] | None = None, servings: int = 4,
                    title: str = "", goal: str = "balanced", custom_weights: str = "",
                    min_preservation: float = 0.75, max_changes: int = 4,
                    keep_unchanged: list[str] | None = None, method: str = "ilp",
                    similarity_model: str = "hybrid") -> dict:
    """Optimise a recipe for a nutritional goal while preserving the dish's identity.

    Runs the integer linear program that picks substitutions and reductions. Returns the changes
    with the reason for each, the optimised ingredient list, per-serving nutrition and health
    scores before and after, the goal improvement and how much of the original identity is kept.

    Args:
        recipe_id: Id of a sample recipe. Leave empty when passing ingredients.
        ingredients: Ingredient lines for a custom recipe, one per ingredient with amounts.
        servings: Number of servings.
        title: Title of a custom recipe.
        goal: One of low_calorie, low_fat, low_sat_fat, low_sugar, low_sodium, high_protein, balanced.
        custom_weights: Overrides goal. Comma-separated nutrient=weight pairs, positive = reduce,
            negative = increase, e.g. "sugar=1, protein=-0.5".
        min_preservation: Identity that must be kept, 0.5-1.0 (1 = unchanged). Higher = more authentic.
        max_changes: Maximum number of ingredients that may change.
        keep_unchanged: Ingredient names that must not change, e.g. ["butter", "garam masala"].
        method: "ilp" (exact, default), "greedy" or "naive" (baselines for comparison).
        similarity_model: How culinary similarity is scored: "hybrid" (default; expert rules plus
            FlavorDB/CulinaryDB evidence), "expert" or "data".
    """
    recipe = _resolve_recipe(recipe_id, ingredients, servings, title)
    goal_obj = _resolve_goal(goal, custom_weights)
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {list(METHODS)}.")
    locked, missing = _ingredient_indices(recipe, keep_unchanged)
    if similarity_model not in ("hybrid", "expert", "data"):
        raise ValueError("similarity_model must be 'hybrid', 'expert' or 'data'.")
    settings = OptimizerSettings(min_preservation=min(1.0, max(0.3, float(min_preservation))),
                                 max_changes=max(1, int(max_changes)), locked=locked,
                                 similarity_model=similarity_model)
    res = optimize(recipe, goal_obj, settings, method=method)
    o, p = res.original_report, res.optimized_report
    out = {
        "recipe": recipe.title, "goal": goal_obj.label, "goal_weights": goal_obj.weights,
        "status": res.status,
        "goal_improvement_percent": round(res.improvement, 1),
        "identity_preserved_percent": round(100 * res.preservation, 1),
        "changes": [{"original": recipe.ingredients[c.index].raw, "change": c.description, "becomes": c.text,
                     "similarity": round(c.similarity, 2), "cooking_note": c.note,
                     "database_evidence": {k: (round(v, 2) if isinstance(v, float) else v)
                                           for k, v in c.evidence.items()}} for c in res.changes],
        "optimized_ingredients": res.optimized.lines(),
        "per_serving_before": _per_serving(o), "per_serving_after": _per_serving(p),
        "scores_before": _scores(o), "scores_after": _scores(p),
        "notes": res.notes,
    }
    if missing:
        out["keep_unchanged_not_found"] = missing
    return out


@_tool
def suggest_substitutes(recipe_id: str = "", ingredients: list[str] | None = None, servings: int = 4,
                        title: str = "", goal: str = "balanced", ingredient: str = "") -> dict:
    """Rank single-ingredient substitutions or reductions for the recipe's problem ingredients.

    Use this when the user asks "what can I swap X for?" or wants options rather than a full plan.

    Args:
        recipe_id: Id of a sample recipe. Leave empty when passing ingredients.
        ingredients: Ingredient lines for a custom recipe.
        servings: Number of servings.
        title: Title of a custom recipe.
        goal: Goal used to rank the options (see list_goals).
        ingredient: Optional ingredient name to restrict the suggestions to, e.g. "butter".
    """
    recipe = _resolve_recipe(recipe_id, ingredients, servings, title)
    sugg = suggest_substitutions(recipe, _resolve_goal(goal, ""), top_k=4)
    q = ingredient.strip().lower()
    if q:
        sugg = [s for s in sugg if q in s.problem.name.lower() or q in s.problem.food.lower()]
    return {"suggestions": [{
        "ingredient": s.problem.name, "option": s.option.description, "becomes": s.option.text,
        "goal_improvement_percent_if_applied_alone": round(s.improvement, 1),
        "similarity": round(s.option.similarity, 2), "cooking_note": s.option.note,
        "change_per_serving": {NUTRIENT_LABELS[n]: round(v, 1) for n, v in s.delta_per_serving.items()
                               if abs(v) >= 0.05},
    } for s in sugg] or [], "message": "" if sugg else "No helpful single edits found for this goal."}


@_tool
def tradeoff_curve(recipe_id: str = "", ingredients: list[str] | None = None, servings: int = 4,
                   title: str = "", goal: str = "balanced") -> dict:
    """Show how much healthier the recipe can get at each level of identity preservation.

    Returns the Pareto-efficient points (identity kept vs goal improvement) and the changes at each,
    so the user can pick how far to go.

    Args:
        recipe_id: Id of a sample recipe. Leave empty when passing ingredients.
        ingredients: Ingredient lines for a custom recipe.
        servings: Number of servings.
        title: Title of a custom recipe.
        goal: Goal to trade off against identity (see list_goals).
    """
    recipe = _resolve_recipe(recipe_id, ingredients, servings, title)
    front = pareto_front(recipe, _resolve_goal(goal, ""), OptimizerSettings(max_changes=None))
    eff = front[front["pareto_efficient"]].sort_values("preservation", ascending=False)
    return {"points": [{"identity_preserved_percent": round(100 * r.preservation, 1),
                        "goal_improvement_percent": round(r.improvement, 1),
                        "n_changes": int(r.n_changes), "changes": r.changes} for r in eff.itertuples()]}


@_tool
def ingredient_profile(ingredient: str, cuisine: str = "") -> dict:
    """Describe one ingredient from the food databases: nutrition per 100 g (USDA-based), flavor notes
    (FlavorDB), how common it is in a cuisine's recipes (CulinaryDB) and the literature on
    cardiometabolic health (DietRx).

    Args:
        ingredient: Ingredient name, e.g. "ghee" or "greek yogurt".
        cuisine: Optional cuisine, e.g. "Indian", "Italian", "American", "Mexican".
    """
    from .nutrition_db import default_db
    food, conf = default_db().match(ingredient)
    if food is None:
        raise ValueError(f"{ingredient!r} is not in the 164-food database.")
    k = default_knowledge()
    out = {"food": food.name, "match_confidence": round(conf, 2), "category": food.category,
           "per_100g": {f"{NUTRIENT_LABELS[n]} ({unit_of(n)})": round(food.per100[n], 1) for n in NUTRIENTS}}
    if k is not None:
        cuisines = k.cuisines_for(cuisine)
        prev = k.prevalence(food.name, cuisines)
        out["flavor_notes_flavordb"] = k.top_descriptors(food.name, 8)
        out["share_of_recipes_using_it_percent"] = None if prev is None else round(100 * prev, 2)
        out["cuisine_basis"] = cuisines or "all CulinaryDB recipes"
        out["dietrx_cardiometabolic_literature"] = k.health_summary(food.name)
    return out


TOOLS = [list_sample_recipes, list_goals, analyze_recipe, optimize_recipe, suggest_substitutes, tradeoff_curve,
         ingredient_profile]


# ---------------------------------------------------------------------------
# Gemini chat session
# ---------------------------------------------------------------------------
def load_env() -> None:
    """Copy non-empty values from .env into the environment (re-read on every call, so a key
    pasted into .env while the app is running is picked up without a restart)."""
    try:
        from dotenv import dotenv_values
    except ImportError:
        return
    for key, value in dotenv_values(PROJECT_ROOT / ".env").items():
        if value:
            os.environ[key] = value


def api_key_available() -> bool:
    """True when a Gemini API key is set in the environment or the .env file."""
    load_env()
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


class RecipeAssistant:
    """A multi-turn Gemini chat whose tools are the optimizer functions above."""

    def __init__(self, model: str | None = None, api_key: str | None = None):
        load_env()
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise AssistantConfigError("No Gemini API key found. Add GEMINI_API_KEY=... to the .env file "
                                       "in the project folder, then restart the app.")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise AssistantConfigError("The google-genai package is missing: pip install google-genai") from exc
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self.retries = 0                 # transient errors (overload, rate limit) retried so far
        self._sleep = time.sleep
        self._client = genai.Client(api_key=key)
        self._chat = self._client.chats.create(
            model=self.model,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=TOOLS,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    maximum_remote_calls=MAX_TOOL_CALLS),
            ),
        )

    def send(self, message: str, app_context: str = "") -> AssistantReply:
        """Send one user message; Gemini may call several tools before it answers."""
        text = f"[App context: {app_context}]\n\n{message}" if app_context else message
        for delay in (*RETRY_DELAYS, None):
            calls: list[ToolCall] = []
            token = _CALL_LOG.set(calls)
            try:
                response = self._chat.send_message(text)
                break
            except Exception as exc:  # noqa: BLE001 - only transient API errors are retried
                if delay is None or getattr(exc, "code", None) not in RETRY_STATUS:
                    raise
                self.retries += 1
                self._sleep(delay)
            finally:
                _CALL_LOG.reset(token)
        answer = response.text or ""
        if not answer:
            answer = ("The assistant stopped before writing an answer (it may have hit the limit of "
                      f"{MAX_TOOL_CALLS} tool calls). Try asking a narrower question.")
        return AssistantReply(answer, calls)
