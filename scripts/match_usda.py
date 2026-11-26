"""Match each food in data/ingredients.csv to a USDA FoodData Central SR Legacy record
and compare our per-100 g values with the official ones.

Candidates are SR Legacy foods whose description contains every key word of our food
name (or of an override query below); among them the record whose nutrient profile is
closest to ours wins. Overrides pin a specific FDC id when the automatic pick is wrong.

Usage:  python scripts/match_usda.py
Needs:  data/external/usda/FoodData_Central_sr_legacy_food_csv_2018-04/ (USDA download)
Writes: data/derived/usda_reference.csv
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SR = ROOT / "data" / "external" / "usda" / "FoodData_Central_sr_legacy_food_csv_2018-04"
OUT = ROOT / "data" / "derived" / "usda_reference.csv"
NUTRIENT_IDS = {"kcal": "1008", "protein": "1003", "carbs": "1005", "fat": "1004", "sat_fat": "1258",
                "sugar": "2000", "fiber": "1079", "sodium": "1093"}
SCALE = {"kcal": 100, "protein": 10, "carbs": 10, "fat": 10, "sat_fat": 5, "sugar": 10, "fiber": 5, "sodium": 200}

# Search words (all must appear in the USDA description) when our name is not specific enough.
QUERY = {
    "butter": "butter salted", "unsalted butter": "butter without salt", "ghee": "butter oil anhydrous",
    "olive oil": "oil olive", "vegetable oil": "oil soybean salad", "canola oil": "oil canola",
    "coconut oil": "oil coconut", "sesame oil": "oil sesame", "lard": "lard",
    "mayonnaise": "salad dressing mayonnaise regular", "light mayonnaise": "mayonnaise light",
    "caesar dressing": "caesar dressing regular", "light caesar dressing": "caesar dressing low calorie",
    "ketchup": "catsup", "mustard": "mustard prepared yellow", "soy sauce": "soy sauce shoyu",
    "low-sodium soy sauce": "soy sauce low sodium", "worcestershire sauce": "worcestershire",
    "vinegar": "vinegar distilled", "marinara sauce": "marinara", "tomato sauce": "tomato sauce canned",
    "no-salt-added tomato sauce": "tomato sauce no salt", "whole milk": "milk whole 3.25%",
    "2% milk": "milk reduced fat 2%", "skim milk": "milk nonfat fluid", "unsweetened almond milk": "almond milk unsweetened",
    "heavy cream": "cream fluid heavy whipping", "half and half": "cream fluid half and half",
    "evaporated skim milk": "milk evaporated nonfat", "sour cream": "cream sour cultured",
    "plain yogurt": "yogurt plain whole milk", "greek yogurt": "yogurt greek plain nonfat",
    "cream cheese": "cheese cream", "light cream cheese": "cheese cream low fat",
    "cheddar cheese": "cheese cheddar", "reduced-fat cheddar": "cheese cheddar reduced fat",
    "mozzarella cheese": "cheese mozzarella whole milk", "part-skim mozzarella": "cheese mozzarella part skim",
    "parmesan cheese": "cheese parmesan hard", "ricotta cheese": "cheese ricotta whole milk",
    "part-skim ricotta": "cheese ricotta part skim", "low-fat cottage cheese": "cheese cottage lowfat 2%",
    "feta cheese": "cheese feta", "paneer": "cheese paneer", "low-fat paneer": "cheese paneer",
    "sweetened condensed milk": "milk condensed sweetened", "egg": "egg whole raw fresh",
    "egg white": "egg white raw fresh", "egg yolk": "egg yolk raw fresh", "granulated sugar": "sugars granulated",
    "brown sugar": "sugars brown", "powdered sugar": "sugars powdered", "jaggery": "sugar jaggery",
    "honey": "honey", "maple syrup": "syrups maple", "unsweetened applesauce": "applesauce canned unsweetened",
    "banana": "bananas raw", "dates": "dates medjool", "raisins": "raisins seedless",
    "semisweet chocolate chips": "chocolate semisweet", "dark chocolate": "chocolate dark 70-85%",
    "milk chocolate": "candies milk chocolate", "cocoa powder": "cocoa dry powder unsweetened",
    "all-purpose flour": "wheat flour white all-purpose enriched", "whole wheat flour": "wheat flour whole-grain",
    "oat flour": "oat flour", "almond flour": "almond flour", "chickpea flour": "chickpea flour besan",
    "whey protein powder": "whey protein isolate", "cornstarch": "cornstarch", "rolled oats": "oats",
    "white rice": "rice white long-grain regular raw enriched", "cooked white rice": "rice white long-grain regular cooked enriched",
    "brown rice": "rice brown long-grain raw", "cooked brown rice": "rice brown long-grain cooked",
    "quinoa": "quinoa uncooked", "cooked quinoa": "quinoa cooked", "pasta": "pasta dry enriched",
    "whole wheat pasta": "pasta whole-wheat dry", "white bread": "bread white commercially prepared",
    "whole wheat bread": "bread whole-wheat commercially prepared", "hamburger bun": "rolls hamburger plain",
    "whole wheat bun": "rolls hamburger whole-wheat", "breadcrumbs": "bread crumbs dry grated plain",
    "croutons": "croutons plain", "flour tortilla": "tortillas flour", "baking powder": "leavening baking powder double-acting",
    "baking soda": "leavening baking soda", "active dry yeast": "yeast baker's active dry", "salt": "salt table",
    "black pepper": "spices pepper black", "vanilla extract": "vanilla extract", "garam masala": "garam masala",
    "turmeric": "spices turmeric", "red chili powder": "spices pepper red or cayenne", "cumin": "spices cumin",
    "paprika": "spices paprika", "garlic powder": "spices garlic powder", "dried oregano": "spices oregano dried",
    "cinnamon": "spices cinnamon", "cardamom": "spices cardamom", "dried fenugreek leaves": "fenugreek",
    "fresh basil": "basil fresh", "fresh cilantro": "coriander (cilantro) leaves raw", "fresh parsley": "parsley fresh",
    "garlic": "garlic raw", "onion": "onions raw", "green onion": "onions spring", "ginger": "ginger root raw",
    "tomato": "tomatoes red ripe raw", "canned crushed tomatoes": "tomatoes crushed canned",
    "tomato paste": "tomato products canned paste", "bell pepper": "peppers sweet green raw", "carrot": "carrots raw",
    "celery": "celery raw", "spinach": "spinach raw", "romaine lettuce": "lettuce cos or romaine raw",
    "broccoli": "broccoli raw", "cauliflower": "cauliflower raw", "green beans": "beans snap green raw",
    "mushrooms": "mushrooms white raw", "potato": "potatoes flesh and skin raw", "sweet potato": "sweet potato raw",
    "zucchini": "squash summer zucchini raw", "cucumber": "cucumber with peel raw", "peas": "peas green frozen",
    "corn kernels": "corn sweet yellow frozen kernels", "avocado": "avocados raw all", "lemon juice": "lemon juice raw",
    "apple": "apples raw with skin", "blueberries": "blueberries raw", "coconut milk": "coconut milk canned",
    "light coconut milk": "coconut milk canned", "chicken broth": "soup chicken broth ready-to-serve",
    "low-sodium chicken broth": "chicken broth less/reduced sodium", "vegetable broth": "vegetable broth ready to serve",
    "water": "water tap drinking", "white wine": "wine table white", "chicken breast": "chicken broilers breast meat only raw",
    "chicken thigh": "chicken broilers thigh meat and skin raw", "skinless chicken thigh": "chicken broilers thigh meat only raw",
    "ground beef": "beef ground 80% lean raw", "lean ground beef": "beef ground 93% lean raw",
    "ground turkey": "turkey ground raw", "bacon": "pork cured bacon unprepared", "turkey bacon": "turkey bacon",
    "italian sausage": "sausage italian pork raw", "chicken sausage": "chicken sausage", "salmon": "fish salmon atlantic farmed raw",
    "shrimp": "crustaceans shrimp raw", "canned tuna": "tuna light canned in water drained", "firm tofu": "tofu raw firm",
    "cooked chickpeas": "chickpeas mature seeds canned drained", "black beans": "beans black canned",
    "lentils": "lentils raw", "cooked lentils": "lentils mature seeds cooked boiled without salt",
    "peanut butter": "peanut butter smooth style with salt", "almonds": "nuts almonds", "walnuts": "nuts walnuts english",
    "cashews": "nuts cashew nuts raw",
}


# No SR Legacy record of the same food: keep our label-based values, do not compare.
NO_EQUIVALENT = {"dried fenugreek leaves", "light coconut milk", "whey protein powder"}


def words(text: str) -> set[str]:
    """Lower-cased, de-pluralised word set of a description."""
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9%'-]+", text.lower())}


def main() -> None:
    """Match every food to its closest USDA SR Legacy record and write the comparison table."""
    foods = list(csv.DictReader(open(ROOT / "data" / "ingredients.csv", encoding="utf-8")))
    desc = {r["fdc_id"]: r["description"] for r in csv.DictReader(open(SR / "food.csv", encoding="utf-8"))}
    want = set(NUTRIENT_IDS.values())
    nut: dict[str, dict] = {}
    with open(SR / "food_nutrient.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["nutrient_id"] in want:
                nut.setdefault(r["fdc_id"], {})[r["nutrient_id"]] = float(r["amount"])
    rows = []
    for f in foods:
        q = words(QUERY.get(f["name"], f["name"]))
        cands = [] if f["name"] in NO_EQUIVALENT else [i for i, d in desc.items() if q <= words(d) and i in nut]
        ours = {k: float(f[k]) for k in NUTRIENT_IDS}

        def dist(i: str) -> float:
            u = nut[i]
            return math.sqrt(sum(((u.get(NUTRIENT_IDS[k], 0.0) - ours[k]) / SCALE[k]) ** 2 for k in NUTRIENT_IDS))
        best = min(cands, key=lambda i: (dist(i), len(desc[i]))) if cands else None
        row = {"name": f["name"], "fdc_id": best or "", "usda_description": desc.get(best, ""),
               "candidates": len(cands), "distance": round(dist(best), 2) if best else ""}
        row["status"] = ("no USDA equivalent" if not best else "matches USDA" if dist(best) <= 0.5
                         else "close USDA variant")
        for k, nid in NUTRIENT_IDS.items():
            row[f"ours_{k}"] = ours[k]
            row[f"usda_{k}"] = nut[best].get(nid, "") if best else ""
        rows.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    matched = [r for r in rows if r["fdc_id"]]
    print(f"matched {len(matched)}/{len(rows)}; unmatched: {[r['name'] for r in rows if not r['fdc_id']]}")


if __name__ == "__main__":
    main()
