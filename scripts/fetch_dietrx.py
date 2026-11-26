"""Download DietRx food-disease associations for the foods in data/ingredient_links.csv.

DietRx (Rath et al., IIIT-Delhi) text-mines MEDLINE for food-disease associations and
labels each as positive (beneficial) or negative (harmful) evidence.
https://cosylab.iiitd.edu.in/dietrx

Usage:  python scripts/fetch_dietrx.py
Needs:  data/external/dietrx/foods.json (the food index scraped from /dietrx/view_all?type=food)
Writes: data/external/dietrx/associations.json  {our dietrx name: {"food": ..., "diseases": [...]}}
"""
from __future__ import annotations

import csv
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://cosylab.iiitd.edu.in"
OUT = ROOT / "data" / "external" / "dietrx" / "associations.json"
PREFERRED = ("Dairy", "Meat and Eggs", "Seafood", "Vegetable", "Fruit", "Cereal", "Legume",
             "Herbs and Spices", "Nuts & Seeds")


def resolve(names: set[str], foods: list[dict]) -> dict[str, dict]:
    """Find each of our DietRx names in the DietRx food index (by common or scientific name)."""
    out = {}
    for name in names:
        if name.startswith("sci:"):  # match on the scientific name
            hits = [f for f in foods if str(f["scientific"]).lower() == name[4:].lower()]
        else:
            hits = [f for f in foods if name in [s.strip().lower() for s in str(f["common"]).split(";")]]
        if not hits:
            continue
        # prefer whole foods over derivatives (oils, seeds) and listed categories
        hits.sort(key=lambda f: (f["category"].startswith("Plant Derivative"),
                                 not any(f["category"].startswith(p) for p in PREFERRED)))
        out[name] = hits[0]
    return out


def fetch(url: str) -> list[dict]:
    """Download one DietRx food page and extract its disease associations."""
    req = urllib.request.Request(BASE + url, headers={"User-Agent": "coursework-recipe-optimizer"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    m = re.search(r"var data = (\[.*?\]);\s", html, re.S)
    if not m:
        return []
    rows = []
    for d in json.loads(m.group(1)):
        assoc = next((v for k, v in d.items() if "Associations" in k), {})
        rows.append({"disease": d.get("Disease Name", {}).get("data"),
                     "category": d.get("Disease Category", {}).get("data"),
                     "positive": int(assoc.get("positive") or 0),
                     "negative": int(assoc.get("negative") or 0),
                     "via_chemicals": int(assoc.get("chemical") or 0)})
    return rows


def main() -> None:
    """Fetch DietRx associations for every linked food, resuming where a previous run stopped."""
    foods = json.loads((ROOT / "data" / "external" / "dietrx" / "foods.json").read_text())
    names = {r["dietrx"] for r in csv.DictReader(open(ROOT / "data" / "ingredient_links.csv", encoding="utf-8"))
             if r["dietrx"]}
    targets = resolve(names, foods)
    print(f"{len(targets)}/{len(names)} names found in DietRx; missing: {sorted(names - set(targets))}")
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, food in sorted(targets.items()):
        if name in done:
            continue
        try:
            rows = fetch(food["url"])
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            print(f"{name}: failed ({exc})")
            continue
        done[name] = {"food": food["common"], "category": food["category"], "diseases": rows}
        OUT.write_text(json.dumps(done), encoding="utf-8")
        print(f"{name}: {len(rows)} disease associations", flush=True)
        time.sleep(1.0)
    print(f"done: {len(done)} foods -> {OUT}")


if __name__ == "__main__":
    main()
