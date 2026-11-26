"""Culinary knowledge mined from computational-gastronomy databases.

Built by ``scripts/build_knowledge.py`` into ``data/derived/knowledge.json`` from:

* **CulinaryDB**: 45,749 recipes from 26 world cuisines. Gives
  - *context similarity*: two ingredients used with the same partners are substitutable
    (cosine of positive-PMI co-occurrence vectors; Teng et al., 2012);
  - *pairing fit*: how well a substitute goes with the other ingredients of this recipe
    (mean PMI with them, compared with the original ingredient's);
  - *cuisine fit*: how common the substitute is in the recipe's cuisine, relative to the
    original (ingredient prevalence; Ahn et al., 2011).
* **FlavorDB**: flavor molecules and their descriptors. Gives *flavor similarity*: cosine of
  TF-IDF-weighted flavor-descriptor profiles.
* **DietRx**: text-mined food-disease associations. Gives a cardiometabolic evidence summary,
  shown as information only (literature mentions are not dose-response evidence).

All scores are in [0, 1]. A component is ``None`` when the databases have no data for it.
"""
from __future__ import annotations

import bisect
import csv
import json
import math
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KNOWLEDGE_PATH = DATA_DIR / "derived" / "knowledge.json"
LINKS_PATH = DATA_DIR / "ingredient_links.csv"

# Our recipe cuisine labels -> CulinaryDB cuisines.
CUISINE_MAP = {
    "american": ["USA", "Canada"],
    "italian-american": ["Italy", "USA"],
    "italian": ["Italy"],
    "indian": ["Indian Subcontinent"],
    "chinese-american": ["China", "USA"],
    "chinese": ["China"],
    "mexican": ["Mexico"],
    "french": ["France"],
    "thai": ["Thailand"],
    "japanese": ["Japan"],
    "middle eastern": ["Middle East"],
    "greek": ["Greece"],
}
# Weights of the components in the combined data-driven similarity.
COMPONENT_WEIGHTS = {"flavor": 0.3, "context": 0.3, "pairing": 0.2, "cuisine": 0.2}
MISSING_PMI = -1.0       # PMI assumed for pairs that (almost) never co-occur in CulinaryDB
NEUTRAL = {"water", "salt", "low-sodium salt", "baking soda", "baking powder"}


def _cosine(a: dict, b: dict, skip: set = frozenset()) -> float:
    keys = (a.keys() & b.keys()) - skip
    num = sum(a[k] * b[k] for k in keys)
    na = math.sqrt(sum(v * v for k, v in a.items() if k not in skip))
    nb = math.sqrt(sum(v * v for k, v in b.items() if k not in skip))
    return num / (na * nb) if na and nb else 0.0


def _percentile(value: float, dist: list[float]) -> float:
    return bisect.bisect_right(dist, value) / len(dist) if dist else value


class CulinaryKnowledge:
    """Flavor, co-occurrence, cuisine and health statistics distilled from the food databases."""

    def __init__(self, path: Path = KNOWLEDGE_PATH, links_path: Path = LINKS_PATH,
                 weights: dict | None = None):
        k = json.loads(Path(path).read_text(encoding="utf-8"))
        self.sources = k["sources"]
        self.crosscheck = k.get("ahn_crosscheck", {})
        cul = k["culinarydb"]
        self.subset = cul.get("subset", "all")       # all | train | test | ahn (independent corpus)
        self.weights = {**COMPONENT_WEIGHTS, **(weights or {})}
        self._role_override = cul.get("role_override")     # food -> id in another recipe corpus
        self._cuisine_map = cul.get("cuisine_map", CUISINE_MAP)
        self.n_recipes = cul["n_recipes"]
        self._count = {int(a): c for a, c in cul["count"].items()}
        self._context = {int(a): {int(b): v for b, v in vec.items()} for a, vec in cul["context"].items()}
        self._pmi = {int(a): {int(b): v for b, v in vec.items()} for a, vec in cul["pmi"].items()}
        self._cuisine_size = cul["cuisine_size"]
        self._cuisine_count = {c: {int(a): n for a, n in cnt.items()} for c, cnt in cul["cuisine_count"].items()}
        self.entity_names = {int(a): n for a, n in cul["entity_names"].items()}
        profiles = k["flavordb"]["profiles"]
        df = Counter(d for p in profiles.values() for d in p["descriptors"])
        n = len(profiles) or 1
        idf = {d: math.log((1 + n) / (1 + c)) + 1 for d, c in df.items()}
        self._flavor = {int(f): {d: math.log1p(c) * idf[d] for d, c in p["descriptors"].items()}
                        for f, p in profiles.items()}
        self._molecules = {int(f): len(p["molecules"]) for f, p in profiles.items()}
        # mean normalised profile: subtracted in recipe-level comparisons so that descriptors
        # shared by almost every food ("sweet", "green") do not dominate
        mean: Counter = Counter()
        for prof in self._flavor.values():
            norm = math.sqrt(sum(v * v for v in prof.values())) or 1.0
            for d, v in prof.items():
                mean[d] += v / norm / len(self._flavor)
        self._flavor_mean = dict(mean)
        self.health = k.get("dietrx", {})
        # Raw cosines are not comparable across components (sparse co-occurrence vectors give
        # small values); each pairwise score is reported as its percentile among all pairs.
        flav = sorted(self._flavor)
        self._flavor_dist = sorted(_cosine(self._flavor[a], self._flavor[b]) for a, b in combinations(flav, 2))
        ctx = sorted(self._context)
        self._context_dist = sorted(_cosine(self._context[a], self._context[b], skip={a, b})
                                    for a, b in combinations(ctx, 2))
        self.links = {}
        for r in csv.DictReader(open(links_path, encoding="utf-8")):
            self.links[r["name"]] = {
                "role": int(r["role_id"]) if r["role_id"] else None,
                "flavor": int(r["flavor_id"]) if r["flavor_id"] else None,
                "dietrx": r["dietrx"] or None,
            }

    # ------------------------------------------------------------------ lookups
    def role(self, food: str) -> int | None:
        """Database id of how the food is used in recipes (CulinaryDB / corpus entity)."""
        if self._role_override is not None:
            return self._role_override.get(food)
        return self.links.get(food, {}).get("role")

    def flavor_id(self, food: str) -> int | None:
        """FlavorDB entity id that describes the food's flavor (possibly a proxy)."""
        return self.links.get(food, {}).get("flavor")

    def cuisines_for(self, label: str) -> list[str]:
        """Corpus cuisine labels that correspond to one of our recipe cuisine names."""
        return self._cuisine_map.get((label or "").strip().lower(), [])

    # ------------------------------------------------------------------ pairwise scores
    def flavor_similarity(self, a: str, b: str) -> float | None:
        """Flavor similarity of two foods (percentile of descriptor-profile cosine), or None."""
        fa, fb = self.flavor_id(a), self.flavor_id(b)
        if fa is None or fb is None or fa not in self._flavor or fb not in self._flavor:
            return None
        return 1.0 if fa == fb else _percentile(_cosine(self._flavor[fa], self._flavor[fb]), self._flavor_dist)

    def context_similarity(self, a: str, b: str) -> float | None:
        """Usage similarity of two foods (percentile of PPMI co-occurrence cosine), or None."""
        ra, rb = self.role(a), self.role(b)
        if ra is None or rb is None:
            return None
        if ra == rb:
            return 1.0
        if ra not in self._context or rb not in self._context:
            return None
        return _percentile(_cosine(self._context[ra], self._context[rb], skip={ra, rb}), self._context_dist)

    def pmi(self, a: int, b: int) -> float:
        """Pointwise mutual information of two role ids; -1 when they (almost) never co-occur."""
        if a == b:
            return 0.0
        return self._pmi.get(a, {}).get(b, MISSING_PMI)

    def _mean_pmi(self, role: int, partners: list[int]) -> float | None:
        ps = [p for p in partners if p != role and p in self._pmi]
        if role not in self._pmi or not ps:
            return None
        return sum(self.pmi(role, p) for p in ps) / len(ps)

    def pairing_fit(self, original: str, substitute: str, partners: list[str]) -> float | None:
        """How well the substitute co-occurs with the recipe's other ingredients, relative to the original."""
        ra, rs = self.role(original), self.role(substitute)
        if ra is None or rs is None:
            return None
        if ra == rs:
            return 1.0
        roles = [self.role(p) for p in partners if p not in NEUTRAL]
        roles = [r for r in roles if r is not None and r not in (ra, rs)]
        pa, ps = self._mean_pmi(ra, roles), self._mean_pmi(rs, roles)
        if pa is None or ps is None:
            return None
        return max(0.0, min(1.0, 1.0 + (ps - pa) / 2.0))

    def prevalence(self, food: str, cuisines: list[str]) -> float | None:
        """Share of the given cuisines' recipes that use the food (all recipes if none given)."""
        r = self.role(food)
        if r is None:
            return None
        cs = [c for c in cuisines if c in self._cuisine_size] or None
        if cs is None:
            return self._count.get(r, 0) / self.n_recipes
        return (sum(self._cuisine_count.get(c, {}).get(r, 0) for c in cs)
                / sum(self._cuisine_size[c] for c in cs))

    def cuisine_fit(self, original: str, substitute: str, cuisines: list[str]) -> float | None:
        """How common the substitute is in the cuisine relative to the original (1 = at least as common)."""
        if self.role(original) == self.role(substitute) and self.role(original) is not None:
            return 1.0
        pa, ps = self.prevalence(original, cuisines), self.prevalence(substitute, cuisines)
        if pa is None or ps is None:
            return None
        return min(1.0, (ps + 0.002) / (pa + 0.002)) ** 0.5

    def substitution_evidence(self, original: str, substitute: str, partners: list[str],
                              cuisines: list[str]) -> dict:
        """Data-driven similarity of replacing ``original`` by ``substitute`` in a recipe whose
        other ingredients are ``partners``. Returns the components and their weighted mean."""
        comp = {
            "flavor": self.flavor_similarity(original, substitute),
            "context": self.context_similarity(original, substitute),
            "pairing": self.pairing_fit(original, substitute, partners),
            "cuisine": self.cuisine_fit(original, substitute, cuisines),
        }
        avail = {k: v for k, v in comp.items() if v is not None}
        if avail:
            avail = {k: v for k, v in avail.items() if self.weights.get(k, 0) > 0}
            w = sum(self.weights[k] for k in avail)
            comp["data_similarity"] = (sum(self.weights[k] * v for k, v in avail.items()) / w) if w else None
        else:
            comp["data_similarity"] = None
        return comp

    # ------------------------------------------------------------------ recipe-level metrics
    def flavor_vector(self, items: list[tuple[str, float]], centered: bool = True) -> dict:
        """Weighted sum of the ingredients' normalised flavor-descriptor profiles (weights grow with
        the square root of the mass), minus the average food profile when ``centered``."""
        out: Counter = Counter()
        total_w = 0.0
        for food, grams in items:
            f = self.flavor_id(food)
            prof = self._flavor.get(f) if f is not None else None
            if not prof or grams <= 0:
                continue
            norm = math.sqrt(sum(v * v for v in prof.values()))
            w = math.sqrt(grams)  # dampen bulk ingredients (flour, water) relative to flavourful ones
            total_w += w
            for d, v in prof.items():
                out[d] += w * v / norm
        if centered:
            for d, m in self._flavor_mean.items():
                out[d] -= total_w * m
        return dict(out)

    def flavor_retention(self, before: list[tuple[str, float]], after: list[tuple[str, float]]) -> float | None:
        """Cosine of the recipe's centred flavor profile before and after optimisation."""
        a, b = self.flavor_vector(before), self.flavor_vector(after)
        return _cosine(a, b) if a and b else None  # centered vectors: 1 = same distinctive character

    def cuisine_typicality(self, foods: list[str], cuisines: list[str]) -> float | None:
        """Mean prevalence (share of the cuisine's recipes using it) of the recipe's ingredients."""
        vals = [self.prevalence(f, cuisines) for f in foods if f not in NEUTRAL]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    def pairing_coherence(self, foods: list[str]) -> float | None:
        """Mean PMI over all ingredient pairs of a recipe (higher = ingredients usually go together)."""
        roles = sorted({self.role(f) for f in foods if f not in NEUTRAL and self.role(f) in self._pmi})
        pairs = list(combinations(roles, 2))
        return sum(self.pmi(a, b) for a, b in pairs) / len(pairs) if pairs else None

    def health_summary(self, food: str) -> dict | None:
        """DietRx cardiometabolic literature summary for a food, or None."""
        name = self.links.get(food, {}).get("dietrx")
        return self.health.get(name) if name else None

    def top_descriptors(self, food: str, k: int = 6) -> list[str]:
        """The food's strongest FlavorDB flavor descriptors."""
        f = self.flavor_id(food)
        prof = self._flavor.get(f, {}) if f is not None else {}
        return [d for d, _ in sorted(prof.items(), key=lambda kv: -kv[1])[:k]]


@lru_cache(maxsize=1)
def default_knowledge() -> CulinaryKnowledge | None:
    """The shared knowledge object, or None when data/derived/knowledge.json has not been built."""
    if not KNOWLEDGE_PATH.exists():
        return None
    return CulinaryKnowledge()
