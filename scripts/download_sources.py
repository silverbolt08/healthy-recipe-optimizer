"""Download the public food databases used by the project into data/external/.

    python scripts/download_sources.py      # CulinaryDB, USDA SR Legacy, Ahn et al., DietRx food index
    python scripts/fetch_flavordb.py        # FlavorDB entities (about 940 requests, ~40 min)
    python scripts/fetch_dietrx.py          # DietRx associations for our foods
    python scripts/match_usda.py            # -> data/derived/usda_reference.csv
    python scripts/build_knowledge.py       # -> data/derived/knowledge.json (used by the app)

The derived files are small and already included, so this is only needed to rebuild them.
"""
from __future__ import annotations

import json
import re
import urllib.request
import zipfile
from pathlib import Path

EXT = Path(__file__).resolve().parent.parent / "data" / "external"
ARCHIVES = {
    "culinarydb/CulinaryDB.zip": "https://cosylab.iiitd.edu.in/culinarydb/static/data/CulinaryDB.zip",
    "usda/sr_legacy.zip": "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip",
    "ahn/flavor_network_data.zip": "https://zenodo.org/api/records/11449658/files/flavor_network_data.zip/content",
}
DIETRX_INDEX = "https://cosylab.iiitd.edu.in/dietrx/view_all?type=food"


def get(url: str) -> bytes:
    """Download a URL and return its bytes."""
    req = urllib.request.Request(url, headers={"User-Agent": "coursework-recipe-optimizer"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()


def main() -> None:
    """Download and extract CulinaryDB, USDA SR Legacy, Ahn et al. and the DietRx food index."""
    for rel, url in ARCHIVES.items():
        path = EXT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            print(f"downloading {url}")
            path.write_bytes(get(url))
        with zipfile.ZipFile(path) as zf:
            for member in zf.namelist():
                if not member.startswith("__MACOSX") and not member.endswith(".xlsx"):
                    zf.extract(member, path.parent)
        print(f"extracted {rel}")
    html = get(DIETRX_INDEX).decode("utf-8", errors="ignore")
    rows = json.loads(re.search(r"var data\s*=\s*(\[\[.*?\]\]);", html, re.S).group(1))
    out = EXT / "dietrx" / "foods.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([{"id": r[0], "category": r[1], "scientific": r[2], "common": r[3], "url": r[4]}
                               for r in rows]), encoding="utf-8")
    print(f"DietRx food index: {len(rows)} foods")


if __name__ == "__main__":
    main()
