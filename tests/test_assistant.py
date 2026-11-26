"""Offline tests for the assistant's tool functions (no Gemini API calls)."""
import json

import pytest

from recipe_optimizer import assistant as A


@pytest.fixture(autouse=True)
def call_log():
    log = []
    token = A._CALL_LOG.set(log)
    yield log
    A._CALL_LOG.reset(token)


def test_tools_build_gemini_schemas():
    types = pytest.importorskip("google.genai.types")
    for fn in A.TOOLS:
        decl = types.FunctionDeclaration.from_callable_with_api_option(callable=fn, api_option="GEMINI_API")
        assert decl.name == fn.__name__ and decl.description


def test_optimize_respects_keep_unchanged_and_logs(call_log):
    out = A.optimize_recipe(recipe_id="butter_chicken", goal="low_calorie", keep_unchanged=["butter"])
    assert out["status"] in ("optimal", "relaxed") and out["goal_improvement_percent"] > 0
    assert all("butter" not in c["original"].lower() for c in out["changes"])
    assert [c.name for c in call_log] == ["optimize_recipe"]
    json.dumps(out)


def test_custom_recipe_and_custom_weights():
    out = A.optimize_recipe(ingredients=["8 oz penne", "1 cup heavy cream", "2 tbsp butter"], servings=2,
                            title="Creamy pasta", custom_weights="saturated fat=1, protein=-0.5")
    assert out["goal_weights"] == {"sat_fat": 1.0, "protein": -0.5}
    assert out["goal_improvement_percent"] > 0


def test_lookup_by_title_and_errors_are_returned_not_raised():
    assert "per_serving" in A.analyze_recipe(recipe_id="Butter Chicken")
    assert "error" in A.optimize_recipe(recipe_id="no such dish")
    assert "error" in A.optimize_recipe(recipe_id="pancakes", custom_weights="vitamins=1")
    assert "error" in A.optimize_recipe(recipe_id="pancakes", goal="keto")


def test_tradeoff_and_suggestions_are_serialisable():
    t = A.tradeoff_curve(recipe_id="chocolate_chip_cookies", goal="low_sugar")
    assert t["points"][0]["identity_preserved_percent"] == 100.0
    s = A.suggest_substitutes(recipe_id="chocolate_chip_cookies", goal="low_sugar", ingredient="sugar")
    assert s["suggestions"] and all("sugar" in x["ingredient"] for x in s["suggestions"])
    json.dumps([t, s])


class _FakeChat:
    """Stands in for a Gemini chat: fails with the given status codes, then answers."""

    def __init__(self, codes):
        self.codes = list(codes)
        self.calls = 0

    def send_message(self, text):
        from google.genai import errors
        self.calls += 1
        if self.codes:
            code = self.codes.pop(0)
            raise (errors.ServerError if code >= 500 else errors.ClientError)(
                code, {"error": {"code": code, "message": "test", "status": "UNAVAILABLE"}})
        return type("Resp", (), {"text": "ok"})()


def _assistant_with(chat):
    a = A.RecipeAssistant.__new__(A.RecipeAssistant)
    a._chat, a.retries, a._sleep, a.model = chat, 0, lambda s: None, "test"
    return a


def test_assistant_retries_transient_errors():
    pytest.importorskip("google.genai")
    chat = _FakeChat([503, 429])
    a = _assistant_with(chat)
    assert a.send("hi").text == "ok"
    assert chat.calls == 3 and a.retries == 2


def test_assistant_gives_up_and_does_not_retry_bad_requests():
    pytest.importorskip("google.genai")
    from google.genai import errors
    a = _assistant_with(_FakeChat([503] * 10))
    with pytest.raises(errors.ServerError):
        a.send("hi")
    assert a.retries == len(A.RETRY_DELAYS)
    chat = _FakeChat([400])
    with pytest.raises(errors.ClientError):
        _assistant_with(chat).send("hi")
    assert chat.calls == 1
