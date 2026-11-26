"""Build data/derived/knowledge.json from the downloaded computational-gastronomy databases.

Sources (downloaded into data/external/ by the fetch scripts / README instructions):
  * CulinaryDB (Bagler lab, IIIT-Delhi): 45,772 recipes from 26 world cuisines, ingredients
    aliased to FlavorDB entity ids  -> ingredient co-occurrence (PPMI) and cuisine prevalence.
  * FlavorDB (Garg et al., 2018): flavor molecules of each ingredient entity with their
    flavor descriptors                -> flavor profiles.
  * Ahn et al. (2011) flavor network: ingredient-compound links (independent source)
                                       -> cross-check of the flavor similarity.
  * DietRx (Rath et al.): text-mined food-disease associations -> health-evidence summary.

Only small, derived statistics for the foods in data/ingredient_links.csv are written, so the
app does not need the raw downloads at run time.

Usage:  python scripts/build_knowledge.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "data" / "external"
OUT = ROOT / "data" / "derived" / "knowledge.json"
MIN_PAIR = 3            # co-occurrences needed before a PMI value is trusted
TOP_CONTEXT = 400       # context entries kept per ingredient vector
MIN_MOLECULES = 10      # sparser FlavorDB profiles are too thin to compare
SPLIT_SEED = 2026      # held-out split of CulinaryDB recipes
# Our recipe cuisine labels -> Ahn et al. cuisine labels (their map.txt regions).
AHN_CUISINES = {
    "american": ["American", "Canada", "Southern_SoulFood", "Cajun_Creole", "Southwestern"],
    "italian": ["Italian", "Italy", "italian"],
    "italian-american": ["Italian", "Italy", "italian", "American", "Canada"],
    "indian": ["India", "Indian", "Pakistan", "Bangladesh"],
    "chinese": ["Chinese", "China", "chinese"],
    "chinese-american": ["Chinese", "China", "chinese", "American", "Canada"],
    "mexican": ["Mexico", "Mexican", "mexico"],
}
CARDIOMETABOLIC = ("Cardiovascular", "Metabolic", "Endocrine", "Nutrition disorder")


def load_links() -> list[dict]:
    """Read data/ingredient_links.csv (each food's database ids)."""
    return list(csv.DictReader(open(ROOT / "data" / "ingredient_links.csv", encoding="utf-8")))


def in_half(recipe_id: str, half: str) -> bool:
    """Deterministic 50/50 split of CulinaryDB recipes (hash of the id, seeded)."""
    h = int(hashlib.sha256(f"{SPLIT_SEED}:{recipe_id}".encode()).hexdigest(), 16) % 2
    return half == "all" or (h == 0) == (half == "train")


def load_culinarydb(half: str = "all") -> tuple[dict, dict]:
    """Load CulinaryDB recipes as sets of entity ids (optionally one half of a fixed split)."""
    cdb = EXT / "culinarydb"
    cuisine = {r["Recipe ID"]: r["Cuisine"] for r in
               csv.DictReader(open(cdb / "01_Recipe_Details.csv", encoding="utf-8", errors="ignore"))}
    recipes: dict[str, set] = defaultdict(set)
    for r in csv.DictReader(open(cdb / "04_Recipe-Ingredients_Aliases.csv", encoding="utf-8", errors="ignore")):
        if r["Entity ID"].strip().isdigit() and in_half(r["Recipe ID"], half):
            recipes[r["Recipe ID"]].add(int(r["Entity ID"]))
    return recipes, cuisine


def culinarydb(links: list[dict], half: str = "all") -> dict:
    """Co-occurrence and cuisine statistics from CulinaryDB for our foods."""
    cdb = EXT / "culinarydb"
    recipes, cuisine = load_culinarydb(half)
    ours = {int(l["role_id"]) for l in links}
    stats = cooccurrence(recipes, cuisine, ours)
    names = {r["Entity ID"]: r["Aliased Ingredient Name"] for r in
             csv.DictReader(open(cdb / "02_Ingredients.csv", encoding="utf-8", errors="ignore"))}
    names.update({r["entity_id"]: r["Compound Ingredient Name"] for r in
                  csv.DictReader(open(cdb / "03_Compound_Ingredients.csv", encoding="utf-8", errors="ignore"))})
    stats["entity_names"] = {k: names[k] for k in {str(a) for a in ours} if k in names}
    stats["subset"] = half
    return stats


def ahn_recipes(links: list[dict]) -> dict:
    """Co-occurrence statistics from Ahn et al.'s 56,498 recipes (allrecipes, epicurious, menupan),
    an independent corpus, keyed by each food's `ahn` name (ingredient_links.csv)."""
    base = EXT / "ahn" / "scirep-cuisines-detail"
    vocab: dict[str, int] = {}
    recipes: dict[str, set] = {}
    cuisine: dict[str, str] = {}
    k = 0
    for fname in ("allr_recipes.txt", "epic_recipes.txt", "menu_recipes.txt"):
        for line in open(base / fname, encoding="utf-8"):
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            rid = f"{fname}:{k}"
            k += 1
            cuisine[rid] = parts[0]
            recipes[rid] = {vocab.setdefault(i, len(vocab)) for i in parts[1:]}
    role = {l["name"]: vocab[l["ahn"]] for l in links if l.get("ahn") and l["ahn"] in vocab}
    stats = cooccurrence(recipes, cuisine, set(role.values()))
    stats["entity_names"] = {str(v): n for n, v in vocab.items() if v in set(role.values())}
    stats["subset"] = "ahn"
    stats["role_override"] = role
    stats["cuisine_map"] = AHN_CUISINES
    return stats


def cooccurrence(recipes: dict, cuisine: dict, ours: set) -> dict:
    """PPMI context vectors, pairwise PMI and per-cuisine counts from a recipe corpus."""
    n = len(recipes)
    count: Counter = Counter()
    for ents in recipes.values():
        count.update(ents)
    pair: dict[int, Counter] = {a: Counter() for a in ours}
    by_cuisine: dict[str, Counter] = defaultdict(Counter)
    cuisine_size: Counter = Counter()
    for rid, ents in recipes.items():
        c = cuisine.get(rid, "Unknown")
        cuisine_size[c] += 1
        for a in ents & ours:
            by_cuisine[c][a] += 1
            pair[a].update(ents - {a})

    def pmi(a: int, b: int, nab: int) -> float:
        return math.log(nab * n / (count[a] * count[b]))

    vectors, pmi_ours = {}, {}
    for a in ours:
        if not count[a]:
            continue
        ppmi = {b: pmi(a, b, k) for b, k in pair[a].items() if k >= MIN_PAIR}
        ppmi = {b: v for b, v in ppmi.items() if v > 0}
        top = dict(sorted(ppmi.items(), key=lambda kv: -kv[1])[:TOP_CONTEXT])
        vectors[a] = {str(b): round(v, 4) for b, v in top.items()}
        pmi_ours[a] = {str(b): round(pmi(a, b, pair[a][b]), 4) for b in ours
                       if b != a and pair[a][b] >= MIN_PAIR}
    return {
        "n_recipes": n,
        "count": {str(a): count[a] for a in ours if count[a]},
        "context": {str(a): v for a, v in vectors.items()},
        "pmi": {str(a): v for a, v in pmi_ours.items()},
        "cuisine_size": dict(cuisine_size),
        "cuisine_count": {c: {str(a): k for a, k in cnt.items()} for c, cnt in by_cuisine.items()},
    }


def flavordb(links: list[dict]) -> dict:
    """Flavor-descriptor profiles of our foods from the downloaded FlavorDB entities."""
    path = EXT / "flavordb" / "flavordb_entities.json"
    entities = {int(e["entity_id"]): e for e in json.loads(path.read_text(encoding="utf-8"))}
    # compound ingredients (garam masala, mayonnaise, ...) = union of their constituents
    syn: dict[str, int] = {}
    for r in csv.DictReader(open(EXT / "culinarydb" / "02_Ingredients.csv", encoding="utf-8", errors="ignore")):
        for s in [r["Aliased Ingredient Name"], *r["Ingredient Synonyms"].split(";")]:
            syn.setdefault(s.strip().lower(), int(r["Entity ID"]))
    constituents = {}
    for r in csv.DictReader(open(EXT / "culinarydb" / "03_Compound_Ingredients.csv", encoding="utf-8", errors="ignore")):
        parts = [syn.get(p.strip().lower()) for p in r["Contituent Ingredients"].split(",")]
        constituents[int(r["entity_id"])] = [p for p in parts if p is not None]
    out = {}
    for fid in {int(l["flavor_id"]) for l in links if l["flavor_id"]}:
        members = constituents.get(fid, [fid])
        mols, desc = set(), Counter()
        for m in members:
            for mol in entities.get(m, {}).get("molecules", []):
                if mol["pubchem_id"] in mols:
                    continue
                mols.add(mol["pubchem_id"])
                for d in (mol.get("flavor_profile") or "").split("@"):
                    if d.strip():
                        desc[d.strip().lower()] += 1
                if str(mol.get("bitter")) == "1":
                    desc["bitter (bitterdb)"] += 1
        if len(mols) >= MIN_MOLECULES:
            out[str(fid)] = {"molecules": sorted(int(m) for m in mols if str(m).isdigit()),
                             "descriptors": dict(desc)}
    return {"entities_downloaded": len(entities), "profiles": out}


def ahn_crosscheck(links: list[dict], flavor: dict, names: dict) -> dict:
    """Correlate FlavorDB molecule overlap with Ahn et al.'s compound overlap for shared pairs."""
    base = EXT / "ahn" / "ingr_comp"
    ingr = {}
    for line in open(base / "ingr_info.tsv", encoding="utf-8").read().splitlines()[1:]:
        i, name, _ = line.split("\t")
        ingr[name] = int(i)
    comp: dict[int, set] = defaultdict(set)
    for line in open(base / "ingr_comp.tsv", encoding="utf-8").read().splitlines()[1:]:
        i, c = line.split("\t")
        comp[int(i)].add(int(c))
    mapped = {}
    for fid in flavor["profiles"]:
        key = names.get(fid, "").strip().lower().replace(" ", "_")
        if key in ingr and comp[ingr[key]]:
            mapped[fid] = comp[ingr[key]]

    def jac(a: set, b: set) -> float:
        return len(a & b) / len(a | b) if a | b else 0.0
    xs, ys = [], []
    for a, b in combinations(sorted(mapped), 2):
        xs.append(jac(set(flavor["profiles"][a]["molecules"]), set(flavor["profiles"][b]["molecules"])))
        ys.append(jac(mapped[a], mapped[b]))
    return {"ingredients_in_both": len(mapped), "pairs": len(xs), "spearman": round(_spearman(xs, ys), 3)}


def _spearman(x: list, y: list) -> float:
    if len(x) < 3:
        return float("nan")

    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def dietrx(links: list[dict]) -> dict:
    """Cardiometabolic literature summary per food from the DietRx associations."""
    data = json.loads((EXT / "dietrx" / "associations.json").read_text(encoding="utf-8"))
    out = {}
    for name, entry in data.items():
        dis = entry["diseases"]
        cm = [d for d in dis if d["category"] and any(k in d["category"] for k in CARDIOMETABOLIC)]
        pos, neg = sum(d["positive"] for d in cm), sum(d["negative"] for d in cm)
        top = sorted(cm, key=lambda d: -(d["positive"] + d["negative"]))[:5]
        out[name] = {
            "dietrx_food": entry["food"],
            "all_associations": len(dis),
            "cardiometabolic_positive": pos, "cardiometabolic_negative": neg,
            "evidence_score": round((pos - neg) / (pos + neg + 5), 3),
            "top_cardiometabolic": [{"disease": d["disease"], "positive": d["positive"],
                                     "negative": d["negative"]} for d in top],
        }
    return out


def write(path: Path, knowledge: dict) -> None:
    """Write a knowledge JSON file compactly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(knowledge, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    """Build knowledge.json plus the held-out and Ahn evaluation files."""
    links = load_links()
    cul = culinarydb(links)
    flav = flavordb(links)
    check = ahn_crosscheck(links, flav, cul["entity_names"])
    health = dietrx(links)
    knowledge = {
        "sources": {
            "CulinaryDB": "https://cosylab.iiitd.edu.in/culinarydb",
            "FlavorDB": "https://cosylab.iiitd.edu.in/flavordb",
            "Ahn et al. 2011 flavor network": "https://doi.org/10.5281/zenodo.11449657",
            "DietRx": "https://cosylab.iiitd.edu.in/dietrx",
        },
        "culinarydb": cul, "flavordb": flav, "ahn_crosscheck": check, "dietrx": health,
    }
    write(OUT, knowledge)
    # Independent-evaluation files: similarity learned on one half of CulinaryDB, typicality measured on
    # the other half, and on Ahn et al.'s separate recipe corpus (see evaluate.py).
    for half in ("train", "test"):
        write(OUT.with_name(f"knowledge_{half}.json"), {**knowledge, "culinarydb": culinarydb(links, half)})
    ahn = ahn_recipes(links)
    write(OUT.with_name("knowledge_ahn.json"), {**knowledge, "culinarydb": ahn})
    print(f"held-out split: train/test files written; Ahn corpus: {ahn['n_recipes']} recipes, "
          f"{len(ahn['role_override'])} of our foods mapped")
    roles = {l["role_id"] for l in links}
    print(f"CulinaryDB: {cul['n_recipes']} recipes, {len(cul['context'])}/{len(roles)} of our role ids seen")
    print(f"FlavorDB: {flav['entities_downloaded']} entities, profiles for {len(flav['profiles'])} flavor ids")
    print(f"Ahn cross-check: {check}")
    print(f"DietRx: {len(health)} foods")
    print(f"-> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
