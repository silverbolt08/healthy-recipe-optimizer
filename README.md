# Healthy Recipe Optimizer

Computational optimisation of recipes for better nutritional profiles while preserving each dish's identity.
Mini project for *Computational Gastronomy*. **Group 40: Shivansh and Arnav.**

## Submission contents

| Item | Where |
|---|---|
| Project report (5 pages) | `docs/Group_40_Project_Report.pdf` (editable copy: `.docx`); in the submission zip under `Report/` |
| Presentation (12 min) | `docs/Group_40_Presentation.pptx` (speaker notes included) and `docs/Group_40_Presentation_Script.md`; in the zip under `Presentation/` |
| Code | this folder: `recipe_optimizer/` (library), `app.py` (app), `evaluate.py` (evaluation), `scripts/` (data pipeline), `tests/` |
| Data | `data/` (curated tables) and `data/derived/` (statistics built from the food databases) |
| Results | `results/` (CSV tables, figures and `summary.md`, produced by `python evaluate.py`) |

## Setup and running

Requires Python 3.10 or newer (developed on 3.13).

```
pip install -r requirements.txt
streamlit run app.py      # interactive optimizer (Deliverable 5), opens http://localhost:8501
python evaluate.py        # batch evaluation -> results/ (Deliverable 4)
python -m pytest          # 141 tests
```

The **Ask the assistant** tab needs a Gemini API key. Copy `.env.example` to `.env` and set `GEMINI_API_KEY=...` (free keys: https://aistudio.google.com/apikey). Everything else works without a key.

The raw database downloads (about 100 MB) are not included. The app and the evaluation use the small derived files in `data/derived/`. To rebuild those, run the scripts in the order listed at the top of `scripts/download_sources.py`.

## Project structure

```
app.py                     Streamlit app (D5)
evaluate.py                Full evaluation (D4) -> results/
recipe_optimizer/
  parser.py                Free-text ingredient parsing (D1)
  nutrition_db.py          164-food composition table and matching (D1)
  analysis.py, health.py   Nutrition report; Nutri-Score, FSA and WHO scores (D1)
  substitution.py          Problem ingredients, substitution options and ranking (D2)
  knowledge.py             Database evidence: flavor, usage, pairing, cuisine fit (D2/D4)
  goals.py, optimizer.py   Goals and the ILP optimiser with baselines (D3)
  evaluation.py            Evaluation metrics and batch runs (D4)
  assistant.py             Gemini assistant with optimiser tools (D5)
scripts/                   Download food databases, match USDA, build data/derived/
data/                      ingredients.csv, substitutions.json, recipes.json, ingredient_links.csv, derived/
tests/                     141 automated tests (pytest)
```

## How the deliverables map to the code

| Deliverable | Where | What it does |
|---|---|---|
| **D1 Nutrition analysis** | `recipe_optimizer/parser.py`, `nutrition_db.py`, `analysis.py`, `health.py` | Parses free-text ingredient lines (`"1 can (28 oz) crushed tomatoes"`, `"2 1/4 cups flour"`, `"3 cloves garlic"`), matches them to a 164-food database and converts them to grams. It then computes calories, protein, carbohydrates, fat, saturated fat, sugar, fibre and sodium for the whole recipe, per serving and per 100 g, plus % daily value, each ingredient's contribution, the macronutrient energy split, Nutri-Score, FSA traffic lights and a WHO-guideline score. |
| **D2 Substitution engine** | `recipe_optimizer/substitution.py`, `data/substitutions.json` | Detects the context (baking vs cooking) and the *signature* ingredients named by the dish (the chocolate in chocolate-chip cookies). It flags the ingredients that drive the goal's unhealthy nutrients, then generates context-aware candidate edits: 91 curated substitution rules (expanded per original ingredient) (with ratio, maximum replaceable fraction and a culinary-similarity score), category reduction policies, and optional data-driven candidates (same food group, cosine-similar nutrient profile). Suggestions are ranked by improvement × similarity. |
| **D3 Optimisation** | `recipe_optimizer/optimizer.py`, `goals.py` | A multiple-choice integer linear program, solved exactly with HiGHS (`scipy.optimize.milp`). Goals: low-calorie, low-fat, low-saturated-fat, low-sugar, low-sodium, high-protein, balanced, or custom weights. |
| **D4 Evaluation** | `recipe_optimizer/evaluation.py`, `evaluate.py`, `results/` | Nutrient deltas, Nutri-Score/FSA/WHO before and after, five preservation metrics, the Pareto trade-off front, and a comparison against greedy and naive baselines over 14 recipes × 7 goals. |
| **D5 Interactive app** | `app.py` | Pick a sample or paste your own recipe, choose a goal and constraints, and see the optimised recipe, the original-vs-optimised profile, the substitution analysis and the trade-off curve. Results download as Markdown or JSON. |

## Natural-language assistant (Gemini)

The **💬 Ask the assistant** tab lets users describe what they want in their own words (*"make the butter chicken lighter but keep it creamy, don't touch the butter"*). Gemini translates the request into calls to the optimizer through function calling, then explains the result.

* Code: `recipe_optimizer/assistant.py`.
* Tools exposed to Gemini:
  * `list_sample_recipes`, `list_goals`
  * `analyze_recipe`: nutrition and problem ingredients.
  * `optimize_recipe`: runs the ILP, with goal or custom weights, identity floor, change limit and ingredients to keep.
  * `suggest_substitutes`, `tradeoff_curve`.
  * `ingredient_profile`: one ingredient's nutrition, FlavorDB flavor notes, CulinaryDB cuisine prevalence and DietRx literature.
* Gemini never computes nutrition itself: every number it reports comes from a tool result.
* Temporary API errors (overload 503, rate limit 429, other 5xx) are retried up to three times, after 2, 5 and 10 seconds.
* Setup: put `GEMINI_API_KEY=...` in `.env` in the project root. `.env.example` shows the format. `GEMINI_MODEL` is optional and defaults to `gemini-2.5-flash`.
* `tests/test_assistant.py` tests the tools offline, with no API calls.

## Computational-gastronomy databases

The expert knowledge base is grounded in public food databases. The raw downloads go in `data/external/` (about 100 MB, not needed at run time). `scripts/` rebuilds the small derived files in `data/derived/` that the app uses.

| Database | What we took | Used for |
|---|---|---|
| [USDA FoodData Central SR Legacy](https://fdc.nal.usda.gov/) | 7,793 foods with full nutrient profiles | **D1 validation:** each of our 164 foods is matched to an FDC record (`data/derived/usda_reference.csv`). 133 match exactly, 18 match a close variant, and 13 have no SR equivalent (paneer, jaggery, erythritol, ...). One value was corrected: coconut oil kcal. |
| [CulinaryDB](https://cosylab.iiitd.edu.in/culinarydb) | 45,749 recipes from 26 cuisines, ingredients aliased to FlavorDB ids | **Usage similarity:** cosine of positive-PMI co-occurrence vectors, i.e. substitutable ingredients share partners. **Pairing fit:** how well a substitute co-occurs with *this* recipe's other ingredients. **Cuisine fit:** prevalence in the recipe's cuisine. |
| [FlavorDB](https://cosylab.iiitd.edu.in/flavordb) | 936 ingredient entities with flavor molecules and descriptors | **Flavor similarity:** cosine of TF-IDF flavor-descriptor profiles. Also gives each ingredient's flavor notes. |
| [DietRx](https://cosylab.iiitd.edu.in/dietrx) | Text-mined food–disease associations for 73 of our foods | **Health evidence:** cardiometabolic literature counts. Shown as information only, not used in the objective, because literature mentions are not dose-response evidence. |
| [Ahn et al. 2011 flavor network](https://doi.org/10.5281/zenodo.11449657) | Ingredient–compound links | Independent cross-check of FlavorDB. |

`data/ingredient_links.csv` maps every food to two database ids:
* a **role** id: how it is used in recipes. Chickpea pasta → pasta.
* a **flavor** id: what it tastes of. Chickpea pasta → chickpea.

Where FlavorDB's profile is too thin (fewer than 10 molecules), a parent ingredient stands in as a proxy. Ghee, for example, uses milk fat.

**Hybrid culinary similarity (the default).** Each curated substitution's similarity is the mean of:
* its expert score, and
* the database evidence, weighted flavor 0.3, usage 0.3, pairing 0.2 and cuisine 0.2. Each component is expressed as a percentile among all ingredient pairs.

Choose *expert* or *data* under **Advanced** in the app. Data-driven "explore" candidates are ranked by flavor and usage similarity instead of nutrient-profile cosine.

**Validation (`results/summary.md`):**
* **The databases agree with the expert scores.** Over 84 curated rules each, Spearman ρ = 0.52 for FlavorDB flavor similarity and 0.48 for CulinaryDB usage similarity (p < 10⁻⁵).
* **Where they disagree, the database is often right.** It rates ghee → olive oil much lower than the expert did, because ghee is an Indian staple and olive oil is not.
* **Hybrid vs expert** (paired, over 98 runs):
  * There is no significant change in nutritional gain, flavor retention or ingredient overlap.
  * Cuisine typicality, measured on CulinaryDB, improves in 11 runs and worsens in 0 (Wilcoxon p = 0.001).
* **Independent check of that typicality gain** (`results/independent_check.csv`). The cuisine-fit term and the typicality metric both use CulinaryDB prevalence, so the result could be built in.
  * **Held-out recipes:** similarity learned on one half of CulinaryDB, typicality measured on the other half. The result is unchanged (11 better, 0 worse, p = 0.001).
  * **Independent corpus:** typicality measured on Ahn et al.'s 57,691 recipes. The gain disappears (6 better, 5 worse, p = 0.51).
  * **Ablation:** dropping the cuisine term removes the CulinaryDB gain (6 better, 5 worse, p = 0.12).
  * **Conclusion:** the gain is not independent evidence of more authentic dishes. It comes from the cuisine term and depends on how each corpus names ingredients. For example, CulinaryDB lists applesauce separately, while Ahn's corpus only has "apple".
  * The hybrid model stays the default because it costs nothing in nutrition and adds explainable evidence, not because it is shown to make dishes more authentic.
* **Data quality caveat.** FlavorDB's molecule sets do not agree with Ahn et al.'s compound sets (ρ ≈ 0 over 1,711 pairs). Some FlavorDB profiles are sparse or duplicated; Pasta duplicates Chickpea, for example. This is why flavor uses descriptor profiles with proxies and a moderate weight.

**New D4 metrics**, computed from the databases and independent of the similarity model:
* **flavor retention:** cosine of the recipe's centred flavor-descriptor profile before and after.
* **cuisine typicality ratio**
* **pairing-coherence change:** mean PMI of the recipe's ingredient pairs.

## The optimisation model (D3)

For each ingredient *i* the engine produces options *O_i* = {keep, reduce by r, replace fraction f with s, …}.
The binary variable *x_io* is 1 when option *o* is chosen.

```
minimise   Σ x_io · [ Σ_n w_n · N_n(o) / D_n  +  λ · v_i · (1 − sim_o) ]
s.t.       Σ_o x_io = 1                      one option per ingredient
           Σ [o ≠ keep] x_io ≤ K             at most K edits
           Σ v_i (1 − sim_o) x_io ≤ 1 − P    identity preservation ≥ P
           L_n ≤ Σ N_n(o) x_io ≤ U_n         goal ratios and guards
           m_lo ≤ Σ grams(o) x_io ≤ m_hi     similar yield
```

* `N_n(o)` is the total of nutrient *n* if option *o* is used.
* `D_n` is the original total, so the objective reads as "% of the original".
* `w_n` are the goal weights (positive to reduce, negative to increase).
* `v_i` is the ingredient's identity weight: ½ mass share + ½ uniform, ×3 for signature ingredients.
* `sim_o` is the option's culinary similarity.

Nutrients add up across ingredients, so the model is exactly linear and solves to proven optimality in about 2 ms.

The **guards** stop "healthy-washing". For example, a low-fat edit may not raise sugar, sodium or calories by more than 10%, and protein may not fall below 75% unless the goal says otherwise. One case shows them at work: for low-sugar cookies, switching to dark chocolate raises saturated fat, so the solver also swaps some butter for canola oil to stay within the guard.

**Signature ingredients** may only take close substitutes (similarity ≥ 0.8) or be reduced by at most 25%.

## Evaluation results (D4)

These are from `python evaluate.py` with the default settings: P = 0.75, K = 4, λ = 0.3, hybrid similarity.

| Method | Mean goal improvement | Mean identity preservation | Mean changes | Mean Nutri-Score gain (grades) |
|---|---|---|---|---|
| Exact ILP | **39.9%** | 0.94 | 3.3 | **0.84** |
| Greedy local search | 39.1% | 0.94 | 3.3 | 0.83 |
| Naive swap-all baseline | 30.7% | 0.96 | 2.2 | 0.60 |

* With the ILP, 59 of 98 recipe × goal runs improve the Nutri-Score grade and none make it worse.
* Per-goal summaries, the 10 largest improvements and Pareto fronts are in `results/summary.md` and the `results/*.png` figures.

## Data

* `data/ingredients.csv` holds per-100 g composition (approximate values based on USDA FoodData Central SR Legacy and manufacturer labels for branded items such as light mayonnaise and chickpea pasta), plus grams per US cup and per piece, the food group, and Nutri-Score fruit/vegetable/legume/nut status.
* `data/substitutions.json` holds the curated rules, reduction policies and title→signature expansions. The similarity scores are heuristic judgements informed by common healthy-cooking substitution guides; they are not sensory measurements.
* `data/recipes.json` holds 14 sample recipes (American, Italian-American, Indian, Chinese-American).

## Limitations

* Nutrients are computed from raw ingredients: cooking losses, water evaporation and oil absorption are ignored.
* Culinary similarity mixes expert scores with database evidence. Neither is a sensory measurement; a blind tasting would be needed to validate it.
* Co-occurrence statistics treat ingredient variants by their recipe role. Skim milk and whole milk are both "milk", so the databases cannot tell reduced-fat versions apart.
* RecipeDB and SpiceRx offer no bulk download or open API, so they were not used. DietRx associations are text-mined and not dose-specific.
* Erythritol is counted as carbohydrate (label convention) with near-zero sugar and energy.
* This is not dietary advice.

## References

* Trattner, Elsweiler & Howard (2017). *Estimating the healthiness of internet recipes: a cross-sectional study.* Frontiers in Public Health. (FSA and WHO recipe scores)
* Howard, Adams & White (2012). *Nutritional content of supermarket ready meals and recipes by television chefs in the United Kingdom.* BMJ.
* Santé publique France (2017). *Nutri-Score* computation rules for general foods.
* UK Department of Health / FSA (2016). *Guide to creating a front of pack nutrition label.*
* WHO (2003). *Diet, nutrition and the prevention of chronic diseases*, TRS 916.
* Ahn, Ahnert, Bagrow & Barabási (2011). *Flavor network and the principles of food pairing.* Scientific Reports 1, 196.
* Garg et al. (2018). *FlavorDB: a database of flavor molecules.* Nucleic Acids Research 46, D1210.
* Bagler et al. *CulinaryDB* and *DietRx*, Complex Systems Lab, IIIT-Delhi (cosylab.iiitd.edu.in).
* Teng, Lin & Adamic (2012). *Recipe recommendation using ingredient networks.* WebSci '12.
* U.S. Department of Agriculture (2018). *FoodData Central, SR Legacy.*
