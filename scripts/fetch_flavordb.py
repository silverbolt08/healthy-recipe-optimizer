"""Download FlavorDB ingredient entities (flavor molecules + descriptors) into a compact JSON file.

FlavorDB (Garg et al., 2018, Nucleic Acids Research) - https://cosylab.iiitd.edu.in/flavordb
Each entity is fetched from its public JSON endpoint; only the fields we use are kept.

Usage:  python scripts/fetch_flavordb.py [max_id]
Writes: data/external/flavordb/flavordb_entities.json
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://cosylab.iiitd.edu.in/flavordb/entities_json?id={}"
OUT = Path(__file__).resolve().parent.parent / "data" / "external" / "flavordb" / "flavordb_entities.json"
KEEP_ENTITY = ("entity_id", "entity_alias_readable", "entity_alias_synonyms", "category_readable",
               "natural_source_name")
KEEP_MOL = ("pubchem_id", "common_name", "flavor_profile", "taste", "odor", "bitter", "super_sweet")


def fetch(i: int) -> dict | None:
    """Download one FlavorDB entity (retrying network errors); None when the id is empty."""
    req = urllib.request.Request(URL.format(i), headers={"User-Agent": "coursework-recipe-optimizer"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            if not raw.strip():
                return None
            d = json.loads(raw)
            return {**{k: d.get(k) for k in KEEP_ENTITY},
                    "molecules": [{k: m.get(k) for k in KEEP_MOL} for m in d.get("molecules", [])]}
        except (json.JSONDecodeError, urllib.error.HTTPError):
            return None
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 * (attempt + 1))
    return None


def main() -> None:
    """Fetch all FlavorDB entities up to max_id, saving progress every 50 ids."""
    max_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if OUT.exists():
        done = {int(e["entity_id"]): e for e in json.loads(OUT.read_text(encoding="utf-8"))}
    misses = 0
    for i in range(max_id + 1):
        if i in done:
            continue
        ent = fetch(i)
        if ent:
            done[i] = ent
        else:
            misses += 1
        if i % 50 == 0:
            OUT.write_text(json.dumps(list(done.values())), encoding="utf-8")
            print(f"id {i}: {len(done)} entities, {misses} empty", flush=True)
        time.sleep(0.15)
    OUT.write_text(json.dumps(list(done.values())), encoding="utf-8")
    print(f"done: {len(done)} entities -> {OUT}")


if __name__ == "__main__":
    main()
