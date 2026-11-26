"""Tests for the database-derived culinary knowledge (FlavorDB, CulinaryDB, DietRx)."""
import csv
import math

import pytest
from scipy.stats import spearmanr

from recipe_optimizer import GOALS, OptimizerSettings, default_kb, load_sample_recipes, optimize
from recipe_optimizer.evaluation import culinary_metrics
from recipe_optimizer.knowledge import DATA_DIR, default_knowledge

K = default_knowledge()
pytestmark = pytest.mark.skipif(K is None, reason="data/derived/knowledge.json not built")
RECIPES = load_sample_recipes()


def test_every_food_is_linked():
    foods = {r["name"] for r in csv.DictReader(open(DATA_DIR / "ingredients.csv", encoding="utf-8"))}
    assert foods == set(K.links)


def test_scores_are_bounded_and_variants_identical():
    assert K.context_similarity("ground beef", "lean ground beef") == 1.0
    assert K.flavor_similarity("cheddar cheese", "reduced-fat cheddar") == 1.0
    for a, b in [("butter", "olive oil"), ("heavy cream", "greek yogurt"), ("white rice", "quinoa")]:
        for v in (K.flavor_similarity(a, b), K.context_similarity(a, b)):
            assert v is None or 0.0 <= v <= 1.0


def test_databases_agree_with_expert_rules():
    kb = default_kb()
    for fn in (K.flavor_similarity, K.context_similarity):
        pairs = [(r.similarity, fn(r.original, r.substitute)) for r in kb.rules]
        pairs = [p for p in pairs if p[1] is not None]
        rho, p = spearmanr(*zip(*pairs))
        assert rho > 0.3 and p < 0.01


def test_cuisine_fit_depends_on_cuisine():
    indian = K.cuisine_fit("ghee", "olive oil", K.cuisines_for("Indian"))
    italian = K.cuisine_fit("ghee", "olive oil", K.cuisines_for("Italian"))
    assert indian < italian <= 1.0


def test_hybrid_options_carry_evidence():
    res = optimize(RECIPES["butter_chicken"], GOALS["low_sat_fat"], OptimizerSettings(similarity_model="hybrid"))
    subs = [c for c in res.changes if c.kind == "substitute"]
    assert subs and all("data_similarity" in c.evidence for c in subs)
    for c in subs:
        assert c.evidence["used_similarity"] == pytest.approx(
            0.5 * c.evidence["expert_similarity"] + 0.5 * c.evidence["data_similarity"])


def test_expert_model_ignores_databases():
    res = optimize(RECIPES["butter_chicken"], GOALS["low_sat_fat"], OptimizerSettings(similarity_model="expert"))
    assert all(not c.evidence for c in res.changes)


def test_culinary_metrics():
    res = optimize(RECIPES["chocolate_chip_cookies"], GOALS["low_sugar"])
    m = culinary_metrics(res, K)
    assert 0 < m["flavor_retention"] <= 1 + 1e-9
    assert m["cuisine_typicality_ratio"] > 0 and not math.isnan(m["pairing_coherence_change"])
    unchanged = optimize(RECIPES["chocolate_chip_cookies"], GOALS["low_sugar"], OptimizerSettings(min_preservation=1.0))
    assert culinary_metrics(unchanged, K)["flavor_retention"] == pytest.approx(1.0)


def test_health_summary():
    h = K.health_summary("butter")
    assert h["cardiometabolic_negative"] >= 0 and -1 <= h["evidence_score"] <= 1


def test_heldout_split_and_independent_corpus():
    d = DATA_DIR / "derived"
    from recipe_optimizer.knowledge import CulinaryKnowledge
    train, test = CulinaryKnowledge(d / "knowledge_train.json"), CulinaryKnowledge(d / "knowledge_test.json")
    assert train.n_recipes + test.n_recipes == K.n_recipes
    assert abs(train.n_recipes - test.n_recipes) < 0.05 * K.n_recipes
    ahn = CulinaryKnowledge(d / "knowledge_ahn.json")
    assert ahn.subset == "ahn" and ahn.role("butter") is not None and ahn.role("granulated sugar") is None
    assert "India" in ahn.cuisines_for("Indian") and "Indian Subcontinent" in K.cuisines_for("Indian")


def test_component_weights_ablation():
    from recipe_optimizer.knowledge import CulinaryKnowledge
    no_cuisine = CulinaryKnowledge(weights={"cuisine": 0})
    partners = ["skinless chicken thigh", "onion", "garlic", "heavy cream"]
    full = K.substitution_evidence("butter", "olive oil", partners, K.cuisines_for("Indian"))
    ablated = no_cuisine.substitution_evidence("butter", "olive oil", partners, K.cuisines_for("Indian"))
    expected = (0.3 * full["flavor"] + 0.3 * full["context"] + 0.2 * full["pairing"]) / 0.8
    assert ablated["data_similarity"] == pytest.approx(expected)
