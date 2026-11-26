"""Deliverable 5 - Interactive Healthy Recipe Optimizer (Streamlit).

Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from recipe_optimizer import (GOALS, OptimizerSettings, analyze_recipe, custom_goal, default_db, default_kb,
                              identify_problem_ingredients, load_sample_recipes, optimize, pareto_front,
                              parse_recipe, signature_ingredients, suggest_substitutions)
from recipe_optimizer.assistant import (RETRY_DELAYS, RETRY_STATUS, AssistantConfigError, RecipeAssistant,
                                        api_key_available)
from recipe_optimizer.evaluation import (compare_methods, culinary_metrics, nutrient_comparison,
                                         preservation_metrics)
from recipe_optimizer.knowledge import default_knowledge
from recipe_optimizer.health import LIGHT_COLORS, NUTRISCORE_COLORS, WHO_CRITERIA
from recipe_optimizer.nutrition_db import NUTRIENT_LABELS, NUTRIENTS, unit_of
from recipe_optimizer.optimizer import METHODS
from recipe_optimizer.substitution import SIMILARITY_MODELS, detect_contexts

st.set_page_config(page_title="Healthy Recipe Optimizer", page_icon="🥗", layout="wide")

ORIGINAL_COLOR = "#9aa5b1"
OPTIMIZED_COLOR = "#2e9e4f"
EXAMPLE_RECIPE = """1 lb ground beef
1 onion, chopped
2 cloves garlic, minced
1 can (14 oz) tomato sauce
1 cup shredded cheddar cheese
1/2 cup sour cream
8 oz penne
1 tsp salt"""

st.markdown("""
<style>
.ns-badge {display:inline-block; min-width:2.2rem; text-align:center; padding:.15rem .55rem; border-radius:.45rem;
           font-weight:700; font-size:1.25rem; color:#fff;}
.light {display:inline-block; padding:.1rem .5rem; border-radius:1rem; color:#fff; font-size:.8rem; margin-right:.25rem;}
.ing-list {list-style:none; padding-left:0; margin:0;}
.ing-list li {padding:.32rem .6rem; border-radius:.4rem; margin-bottom:.25rem; background:rgba(127,127,127,.08);}
.ing-list li.changed {background:rgba(46,158,79,.16); border-left:4px solid #2e9e4f;}
.ing-list li.removed {background:rgba(214,69,69,.12); border-left:4px solid #d64545; text-decoration:line-through;}
.ing-list li .tag {font-size:.75rem; opacity:.75; margin-left:.4rem;}
.small-note {font-size:.85rem; opacity:.8;}
[data-testid="stMetricValue"] {font-size:1.55rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def resources():
    """Load the food database, knowledge base and sample recipes once per server."""
    db = default_db()
    return db, default_kb(), load_sample_recipes(db=db)


db, kb, samples = resources()
knowledge = default_knowledge()


def ns_badge(grade: str) -> str:
    """HTML badge for a Nutri-Score grade in its official colour."""
    return f'<span class="ns-badge" style="background:{NUTRISCORE_COLORS[grade]}">{grade}</span>'


def lights_html(lights: dict) -> str:
    """HTML pills for the FSA traffic lights."""
    names = {"fat": "Fat", "sat_fat": "Saturates", "sugar": "Sugars", "sodium": "Salt"}
    return "".join(f'<span class="light" style="background:{LIGHT_COLORS[v]}">{names[k]}: {v}</span>'
                   for k, v in lights.items())


# ---------------------------------------------------------------------------
# Sidebar: recipe, goal, constraints
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1 · Recipe")
    source = st.radio("Recipe source", ["Sample recipe", "Enter my own"], horizontal=True, label_visibility="collapsed")
    if source == "Sample recipe":
        rid = st.selectbox("Recipe", list(samples), format_func=lambda k: f"{samples[k].title} ({samples[k].cuisine})")
        base = samples[rid]
        servings = st.number_input("Servings", 1, 100, base.servings)
        recipe = parse_recipe(base.title, base.lines(), servings, base.contexts, base.instructions,
                              base.cuisine, base.id, db)
    else:
        title = st.text_input("Recipe title", "Cheesy Beef Pasta Bake")
        servings = st.number_input("Servings", 1, 100, 4)
        lines = st.text_area("Ingredients (one per line)", EXAMPLE_RECIPE, height=220,
                             help="Quantities, units and free text are parsed automatically, e.g. "
                                  "'2 1/4 cups flour', '1 can (14 oz) coconut milk', '3 cloves garlic'.")
        ctx = st.selectbox("Cooking context", ["auto", "baking", "cooking"],
                           help="Substitutions depend on context: e.g. applesauce for butter only in baking.")
        recipe = parse_recipe(title, lines.splitlines(), servings, ctx, db=db)
        rid = f"custom-{hash((title, lines, ctx))}"

    st.header("2 · Nutritional goal")
    goal_keys = list(GOALS) + ["custom"]
    gk = st.selectbox("Goal", goal_keys, format_func=lambda k: GOALS[k].label if k in GOALS else "Custom weights")
    if gk == "custom":
        st.caption("Positive weight = reduce, negative = increase.")
        weights = {}
        for n in NUTRIENTS:
            default = {"kcal": 0.5, "sat_fat": 0.5}.get(n, 0.0)
            weights[n] = st.slider(NUTRIENT_LABELS[n], -1.0, 1.0, default, 0.1, key=f"w_{n}")
        goal = custom_goal(weights)
    else:
        goal = GOALS[gk]
    st.caption(goal.description)

    st.header("3 · Constraints")
    min_pres = st.slider("Minimum identity preservation", 0.50, 1.00, 0.75, 0.05,
                         help="How close the dish must stay to the original (1 = unchanged). Lower values allow "
                              "bolder substitutions.")
    max_changes = st.slider("Maximum ingredient changes", 1, max(1, len(recipe.ingredients)),
                            min(4, max(1, len(recipe.ingredients))))
    labels = {i: ing.raw for i, ing in enumerate(recipe.ingredients)}
    auto_sig = sorted(signature_ingredients(recipe, kb))
    signature = st.multiselect("Signature ingredients (protected)", list(labels), default=auto_sig,
                               format_func=labels.get, key=f"sig_{rid}",
                               help="Ingredients that define the dish. They can only get close substitutes "
                                    "(similarity >= 0.8) or be reduced by at most 25%. Auto-detected from the title.")
    locked = st.multiselect("Locked ingredients (never change)", list(labels), default=[],
                            format_func=labels.get, key=f"lock_{rid}")
    with st.expander("Advanced"):
        method = st.radio("Optimisation method", list(METHODS), format_func=METHODS.get)
        sim_models = list(SIMILARITY_MODELS) if knowledge else ["expert"]
        sim_model = st.radio("Culinary similarity", sim_models, index=sim_models.index("hybrid") if knowledge else 0,
                             format_func=SIMILARITY_MODELS.get,
                             help="How similar a substitute is to the original. 'Expert' uses the curated rule "
                                  "scores; 'database evidence' adds flavor (FlavorDB), recipe usage, pairing and "
                                  "cuisine fit (CulinaryDB).")
        lam = st.slider("Preservation weight λ in the objective", 0.0, 2.0, 0.3, 0.05,
                        help="Trade-off inside the objective: higher λ prefers gentler edits even when the "
                             "preservation constraint is not binding.")
        explore = st.checkbox("Include data-driven substitutes", False,
                              help="Adds nutritionally similar foods from the same food group that are not in "
                                   "the curated knowledge base (flagged as not culinary-validated).")
        guard = st.slider("Allowed rise in other 'bad' nutrients", 0.0, 0.5, 0.10, 0.05,
                          help="E.g. a low-fat edit may not raise sugar, sodium or calories by more than this.")

settings = OptimizerSettings(min_preservation=min_pres, preservation_weight=lam, max_changes=max_changes,
                             locked=frozenset(locked), signature=frozenset(signature), explore=explore,
                             guard_tolerance=guard, similarity_model=sim_model)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🥗 Healthy Recipe Optimizer")
st.caption("Computational optimisation of recipes for better nutrition — while keeping the dish recognisable.")

if not recipe.ingredients:
    st.info("Add some ingredients to get started.")
    st.stop()

result = optimize(recipe, goal, settings, kb, method)
orig_rep, opt_rep = result.original_report, result.optimized_report
contexts = detect_contexts(recipe)

h1, h2 = st.columns([3, 2])
with h1:
    st.subheader(recipe.title)
    st.markdown(
        f"Serves **{recipe.servings}** · context **{', '.join(sorted(contexts))}** · goal **{goal.label}** · "
        f"{orig_rep.matched_lines}/{orig_rep.total_lines} ingredients matched to the nutrition database")
    if orig_rep.unmatched:
        st.warning("Not found in the database (counted as zero): " + ", ".join(orig_rep.unmatched))
    if orig_rep.estimated:
        st.caption("Estimated amounts: " + ", ".join(orig_rep.estimated))
with h2:
    st.markdown(
        f"Nutri-Score {ns_badge(orig_rep.nutri_score.grade)} → {ns_badge(opt_rep.nutri_score.grade)} &nbsp; "
        f"<span class='small-note'>goal improvement <b>{result.improvement:.1f}%</b> · identity preserved "
        f"<b>{100 * result.preservation:.0f}%</b> · {len(result.changes)} change(s)</span>",
        unsafe_allow_html=True)
for note in result.notes:
    st.info(note)

SHORT = {"kcal": "Calories", "protein": "Protein", "carbs": "Carbs", "fat": "Fat", "sat_fat": "Sat. fat",
         "sugar": "Sugars", "sodium": "Sodium"}
st.caption("Optimized recipe, per serving (change vs. original)")
cols = st.columns(7)
for col, n in zip(cols, SHORT):
    o, p = orig_rep.per_serving[n], opt_rep.per_serving[n]
    fmt = "{:.0f}" if n in ("kcal", "sodium") else "{:.1f}"
    col.metric(SHORT[n], f"{fmt.format(p)} {unit_of(n)}",
               f"{fmt.format(p - o)} {unit_of(n)}", delta_color="normal" if n == "protein" else "inverse")

tab_recipe, tab_nutr, tab_subs, tab_eval, tab_chat, tab_about = st.tabs(
    ["🍽️ Optimized recipe", "📊 Nutrition comparison", "🔍 Ingredients & substitutes",
     "⚖️ Trade-off & evaluation", "💬 Ask the assistant", "ℹ️ How it works"])

# ---------------------------------------------------------------------------
# Tab 1: original vs optimised recipe
# ---------------------------------------------------------------------------
with tab_recipe:
    c1, c2 = st.columns(2)
    changed = {o.index: o for o in result.changes}
    with c1:
        st.markdown("#### Original")
        items = []
        for i, ing in enumerate(recipe.ingredients):
            cls = "removed" if i in changed and not changed[i].components else ""
            sig = "<span class='tag'>★ signature</span>" if i in signature else ""
            items.append(f"<li class='{cls}'>{html.escape(ing.raw)}{sig}</li>")
        st.markdown(f"<ul class='ing-list'>{''.join(items)}</ul>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"#### Optimized — {goal.label.lower()}")
        items = []
        for opt in result.chosen:
            if opt.kind == "keep":
                items.append(f"<li>{html.escape(recipe.ingredients[opt.index].raw)}</li>")
            elif not opt.components:
                items.append(f"<li class='removed'>{html.escape(recipe.ingredients[opt.index].raw)}"
                             f"<span class='tag'>omitted</span></li>")
            else:
                items.append(f"<li class='changed'>{html.escape(opt.text)}"
                             f"<span class='tag'>{html.escape(opt.description.lower())}</span></li>")
        st.markdown(f"<ul class='ing-list'>{''.join(items)}</ul>", unsafe_allow_html=True)

    st.markdown("#### What changed and why")
    if result.changes:
        table = result.change_table()
        show = table[["Original", "Becomes", "Similarity", "Δ Calories /serving", "Δ Saturated fat /serving",
                      "Δ Sugars /serving", "Δ Sodium /serving", "Δ Protein /serving", "Why / how"]]
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%+.1f") for c in show.columns
                                    if c.startswith("Δ")})
        ev_rows = [{"Original": recipe.ingredients[o.index].raw, "Becomes": o.text,
                    "Expert": o.evidence.get("expert_similarity"),
                    "Flavor (FlavorDB)": o.evidence.get("flavor"), "Usage (CulinaryDB)": o.evidence.get("context"),
                    "Pairs with recipe": o.evidence.get("pairing"), "Cuisine fit": o.evidence.get("cuisine"),
                    "Used similarity": o.evidence.get("used_similarity")}
                   for o in result.changes if o.evidence]
        if ev_rows:
            with st.expander("Database evidence behind each substitution"):
                st.dataframe(pd.DataFrame(ev_rows), hide_index=True, width="stretch",
                             column_config={c: st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")
                                            for c in ("Expert", "Flavor (FlavorDB)", "Usage (CulinaryDB)",
                                                      "Pairs with recipe", "Cuisine fit", "Used similarity")})
                st.caption("Flavor: similarity of FlavorDB flavor-descriptor profiles. Usage: whether the two "
                           "ingredients are used with the same partners across 45,749 CulinaryDB recipes. Pairs "
                           "with recipe: how well the substitute co-occurs with this recipe's other ingredients. "
                           "Cuisine fit: how common the substitute is in the recipe's cuisine compared with the "
                           "original. Scores are percentiles among all ingredient pairs (1 = same ingredient).")
    else:
        st.info("No change improves this goal within the current constraints. Try lowering the minimum "
                "preservation or allowing more changes.")
    if recipe.instructions:
        with st.expander("Method (original)"):
            for k, step in enumerate(recipe.instructions, 1):
                st.markdown(f"{k}. {step}")

    md = result.optimized.to_markdown()
    md += "\n## Changes\n\n" + "\n".join(f"- **{recipe.ingredients[o.index].raw}** → {o.text}. {o.note}"
                                          for o in result.changes)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download optimized recipe (Markdown)", md, file_name="optimized_recipe.md")
    export = {
        "title": result.optimized.title, "servings": recipe.servings, "goal": goal.key,
        "ingredients": result.optimized.lines(),
        "nutrition_per_serving": {"original": orig_rep.per_serving, "optimized": opt_rep.per_serving},
        "identity_preservation": result.preservation, "goal_improvement_pct": result.improvement,
    }
    d2.download_button("⬇️ Download results (JSON)", json.dumps(export, indent=2), file_name="optimized_recipe.json")

# ---------------------------------------------------------------------------
# Tab 2: nutrition comparison
# ---------------------------------------------------------------------------
with tab_nutr:
    comp = nutrient_comparison(orig_rep, opt_rep)
    fig = go.Figure()
    fig.add_bar(x=comp["Nutrient"], y=comp["Original % DV"], name="Original", marker_color=ORIGINAL_COLOR)
    fig.add_bar(x=comp["Nutrient"], y=comp["Optimized % DV"], name="Optimized", marker_color=OPTIMIZED_COLOR)
    fig.update_layout(barmode="group", height=380, yaxis_title="% of daily value per serving",
                      margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(comp.drop(columns="key"), hide_index=True, width="stretch",
                 column_config={
                     "Original / serving": st.column_config.NumberColumn(format="%.1f"),
                     "Optimized / serving": st.column_config.NumberColumn(format="%.1f"),
                     "Change": st.column_config.NumberColumn(format="%+.1f"),
                     "Change %": st.column_config.NumberColumn(format="%+.0f%%"),
                     "Original % DV": st.column_config.NumberColumn(format="%.0f%%"),
                     "Optimized % DV": st.column_config.NumberColumn(format="%.0f%%"),
                 })
    a, b = st.columns(2)
    for col, rep, label in ((a, orig_rep, "Original"), (b, opt_rep, "Optimized")):
        with col:
            st.markdown(f"##### {label}")
            st.markdown(f"Nutri-Score {ns_badge(rep.nutri_score.grade)} "
                        f"<span class='small-note'>({rep.nutri_score.score} points)</span>",
                        unsafe_allow_html=True)
            st.markdown("FSA traffic lights (per 100 g): " + lights_html(rep.traffic_lights)
                        + f" <span class='small-note'>score {rep.fsa_score}/12</span>", unsafe_allow_html=True)
            st.markdown(f"WHO guideline score: **{rep.who_score}/7**")
            pie = go.Figure(go.Pie(labels=["Protein", "Carbohydrate", "Fat"],
                                   values=[rep.energy_split[k] for k in ("protein", "carbs", "fat")],
                                   hole=0.55, marker_colors=["#4c78a8", "#f2b134", "#e45756"], sort=False))
            pie.update_layout(height=240, margin=dict(t=10, b=10, l=10, r=10), showlegend=True,
                              title=dict(text="Energy from macronutrients", font_size=13))
            st.plotly_chart(pie, width="stretch", key=f"pie_{label}")
    who = pd.DataFrame({"WHO goal": [t for _, t in WHO_CRITERIA],
                        "Original": ["✅" if orig_rep.who_checks[k] else "—" for k, _ in WHO_CRITERIA],
                        "Optimized": ["✅" if opt_rep.who_checks[k] else "—" for k, _ in WHO_CRITERIA]})
    st.dataframe(who, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Tab 3: ingredient analysis (D1) and substitution engine (D2)
# ---------------------------------------------------------------------------
with tab_subs:
    st.markdown("#### Parsed ingredients and nutrient contributions")
    contrib = orig_rep.contributions.copy()
    st.dataframe(contrib[["Ingredient", "Matched food", "Category", "Grams", "Match confidence", "kcal",
                          "protein", "fat", "sat_fat", "sugar", "sodium"]],
                 hide_index=True, width="stretch",
                 column_config={"Grams": st.column_config.NumberColumn(format="%.0f"),
                                "kcal": st.column_config.NumberColumn("kcal", format="%.0f"),
                                "sodium": st.column_config.NumberColumn("sodium (mg)", format="%.0f"),
                                **{n: st.column_config.NumberColumn(f"{n} (g)", format="%.1f")
                                   for n in ("protein", "fat", "sat_fat", "sugar")}})
    shares = orig_rep.shares()[["kcal", "fat", "sat_fat", "sugar", "sodium", "protein", "fiber"]]
    heat = go.Figure(go.Heatmap(
        z=shares.values, x=[NUTRIENT_LABELS[c] for c in shares.columns], y=list(shares.index),
        colorscale="YlOrRd", zmin=0, zmax=100, text=shares.round(0).values, texttemplate="%{text:.0f}%",
        colorbar=dict(title="% of total")))
    heat.update_layout(height=max(280, 34 * len(shares)), margin=dict(t=30, b=10), yaxis_autorange="reversed",
                       title=dict(text="Share of each nutrient contributed by each ingredient", font_size=14))
    st.plotly_chart(heat, width="stretch")

    if knowledge is not None:
        st.markdown("#### Ingredient profiles from food databases")
        cuisines = knowledge.cuisines_for(recipe.cuisine)
        prof_rows = []
        for ing in recipe.ingredients:
            if ing.food is None:
                continue
            h = knowledge.health_summary(ing.food.name)
            prev = knowledge.prevalence(ing.food.name, cuisines)
            prof_rows.append({
                "Ingredient": ing.raw,
                "Flavor notes (FlavorDB)": ", ".join(knowledge.top_descriptors(ing.food.name, 5)) or "—",
                f"In % of {'/'.join(cuisines) or 'all'} recipes (CulinaryDB)": None if prev is None else 100 * prev,
                "Cardiometabolic literature (DietRx) +/−":
                    f"{h['cardiometabolic_positive']} / {h['cardiometabolic_negative']}" if h else "—",
            })
        st.dataframe(pd.DataFrame(prof_rows), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f%%")
                                    for c in prof_rows[0] if c.startswith("In %")} if prof_rows else None)
        st.caption("DietRx counts MEDLINE-mined associations between a food and cardiovascular, metabolic or "
                   "endocrine conditions (+ beneficial, − harmful). They describe the literature, not the dose "
                   "in this recipe, so they are shown for information and are not used by the optimizer.")

    st.markdown(f"#### Problem ingredients for the *{goal.label.lower()}* goal")
    problems = identify_problem_ingredients(recipe, goal)
    if not problems:
        st.success("No single ingredient dominates the nutrients this goal targets.")
    for p in problems:
        st.markdown(f"**{p.name}** — impact {100 * p.impact:.0f}%  \n" + "  \n".join(f"• {r}" for r in p.reasons))

    st.markdown("#### Ranked substitution suggestions (each applied on its own)")
    sugg = suggest_substitutions(recipe, goal, kb, explore=explore, signature=set(signature),
                                 knowledge=knowledge if sim_model != "expert" or explore else None,
                                 similarity_model=sim_model)
    if sugg:
        st.dataframe(pd.DataFrame([{
            "Ingredient": s.problem.name, "Suggestion": s.option.text,
            "Goal improvement %": s.improvement, "Similarity": s.option.similarity, "Score": s.score,
            "Δ kcal /serving": s.delta_per_serving["kcal"], "Source": s.option.source, "Note": s.option.note,
        } for s in sugg]), hide_index=True, width="stretch",
            column_config={"Goal improvement %": st.column_config.NumberColumn(format="%.1f"),
                           "Similarity": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                           "Score": st.column_config.NumberColumn(format="%.1f"),
                           "Δ kcal /serving": st.column_config.NumberColumn(format="%+.0f")})
        st.caption("Score = goal improvement × culinary similarity. The optimizer (first tab) picks the best "
                   "*combination* subject to the constraints, which can differ from the top single suggestions.")
    else:
        st.info("No helpful substitutions found for the flagged ingredients.")

# ---------------------------------------------------------------------------
# Tab 4: trade-off and evaluation (D4)
# ---------------------------------------------------------------------------
with tab_eval:
    st.markdown("#### Nutrition vs. identity trade-off (Pareto front)")
    front = pareto_front(recipe, goal, settings, kb)
    if not front.empty:
        eff = front[front["pareto_efficient"]].sort_values("preservation")
        fig = go.Figure()
        fig.add_scatter(x=100 * eff["preservation"], y=eff["improvement"], mode="lines+markers",
                        name="Pareto-optimal recipes", line=dict(color=OPTIMIZED_COLOR, shape="hv"),
                        text=eff["changes"], hovertemplate="%{text}<br>preserved %{x:.0f}%, improved %{y:.1f}%<extra></extra>")
        fig.add_scatter(x=[100 * result.preservation], y=[result.improvement], mode="markers", name="Current solution",
                        marker=dict(size=16, color="#d64545", symbol="star"))
        fig.add_vline(x=100 * min_pres, line_dash="dot", annotation_text="min. preservation", line_color="#888")
        fig.update_layout(height=420, xaxis_title="Identity preservation (%)", yaxis_title="Goal improvement (%)",
                          xaxis_autorange="reversed", margin=dict(t=30), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.caption("Each point is the best recipe the ILP finds when at least that much of the original's identity "
                   "must be preserved (ε-constraint method, same change limit). Moving right-to-left trades "
                   "authenticity for health.")
        with st.expander("Pareto points"):
            st.dataframe(eff[["preservation", "improvement", "n_changes", "changes"]], hide_index=True, width="stretch")

    st.markdown("#### Recipe-preservation metrics")
    pm = preservation_metrics(result)
    m = st.columns(6)
    m[0].metric("Identity preservation", f"{100 * pm['identity_preservation']:.0f}%")
    m[1].metric("Ingredient Jaccard", f"{pm['ingredient_jaccard']:.2f}")
    m[2].metric("Mass cosine", f"{pm['mass_cosine']:.2f}")
    m[3].metric("Mass kept unchanged", f"{100 * pm['mass_overlap']:.0f}%")
    m[4].metric("Food-group cosine", f"{pm['food_group_cosine']:.2f}")
    m[5].metric("Lines unchanged", f"{100 * pm['unchanged_fraction']:.0f}%")
    cmx = culinary_metrics(result, knowledge) if knowledge is not None else {}
    if cmx:
        st.markdown("#### Culinary character (from FlavorDB and CulinaryDB)")
        c = st.columns(3)
        fr = cmx["flavor_retention"]
        c[0].metric("Flavor profile retained", "—" if fr is None else f"{fr:.2f}",
                    help="Cosine similarity of the recipe's distinctive flavor-descriptor profile before and after.")
        c[1].metric("Cuisine typicality", f"{100 * cmx['cuisine_typicality_ratio']:.0f}%",
                    help="How common the ingredients are in the recipe's cuisine after the changes, relative to "
                         "before (100% = equally typical).")
        c[2].metric("Ingredient pairing", f"{cmx['pairing_coherence_change']:+.2f}",
                    help="Change in the mean PMI of ingredient pairs across CulinaryDB recipes (0 = pairs go "
                         "together as well as before; negative = less usual combinations).")

    st.markdown("#### Method comparison")
    cm = compare_methods(recipe, goal, settings, kb)
    cm["Method"] = cm["method"].map(METHODS)
    st.dataframe(cm[["Method", "goal_improvement_pct", "identity_preservation", "ingredient_jaccard",
                     "nutriscore_grade_before", "nutriscore_grade_after", "n_changes", "efficiency", "solve_ms",
                     "changes"]].rename(columns={
                         "goal_improvement_pct": "Goal improvement %", "identity_preservation": "Preservation",
                         "ingredient_jaccard": "Jaccard", "nutriscore_grade_before": "Nutri-Score before",
                         "nutriscore_grade_after": "after", "n_changes": "Changes", "efficiency": "Efficiency",
                         "solve_ms": "Time (ms)", "changes": "Edits"}),
                 hide_index=True, width="stretch",
                 column_config={"Goal improvement %": st.column_config.NumberColumn(format="%.1f"),
                                "Preservation": st.column_config.NumberColumn(format="%.2f"),
                                "Jaccard": st.column_config.NumberColumn(format="%.2f"),
                                "Efficiency": st.column_config.NumberColumn(format="%.2f"),
                                "Time (ms)": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Efficiency = goal improvement (%) per percentage point of identity lost. The naive baseline swaps "
               "every flagged ingredient for its nutritionally best substitute, ignoring identity and constraints.")

# ---------------------------------------------------------------------------
# Tab 5: natural-language assistant (Gemini + the optimizer as tools)
# ---------------------------------------------------------------------------
with tab_chat:
    st.markdown("Describe what you want in your own words, e.g. *\"Make this lighter but keep it creamy\"* or "
                "*\"I want more protein and less sugar in the pancakes, don't touch the maple syrup\"*. "
                "Gemini turns your request into calls to the optimizer above, and every number it reports "
                "comes from those calls.")
    if not api_key_available():
        st.info("To enable the assistant, put your Gemini API key in the `.env` file in the project folder "
                "(`GEMINI_API_KEY=...`), save it and reload this page.")
    else:
        if source == "Sample recipe":
            app_context = (f"the user has selected sample recipe_id={rid} ({recipe.title}), servings="
                           f"{recipe.servings}; sidebar goal: {goal.label}")
        else:
            app_context = (f"the user is editing a custom recipe titled {recipe.title!r}, servings="
                           f"{recipe.servings}, ingredients: {[ing.raw for ing in recipe.ingredients]}; "
                           f"sidebar goal: {goal.label}")
        chat_box = st.container(height=520)
        history = st.session_state.setdefault("chat_history", [])
        with chat_box:
            for turn in history:
                with st.chat_message(turn["role"]):
                    st.markdown(turn["text"])
                    for call in turn.get("tool_calls", []):
                        with st.expander(f"🔧 {call.name}"):
                            st.caption("Arguments")
                            st.json(call.args, expanded=False)
                            st.caption("Result")
                            st.json(call.result, expanded=False)
        c_in, c_clear = st.columns([6, 1])
        prompt = c_in.chat_input("Ask about this recipe or describe your goal…")
        if c_clear.button("Clear chat"):
            st.session_state.pop("chat_history", None)
            st.session_state.pop("assistant", None)
            st.rerun()
        if prompt:
            history.append({"role": "user", "text": prompt})
            try:
                if "assistant" not in st.session_state:
                    st.session_state["assistant"] = RecipeAssistant()
                with st.spinner("Thinking and running the optimizer…"):
                    reply = st.session_state["assistant"].send(prompt, app_context)
                history.append({"role": "assistant", "text": reply.text, "tool_calls": reply.tool_calls})
            except AssistantConfigError as exc:
                history.append({"role": "assistant", "text": f"⚠️ {exc}"})
            except Exception as exc:  # API, network or quota errors from the Gemini SDK
                if getattr(exc, "code", None) in RETRY_STATUS:
                    msg = (f"⚠️ Gemini is overloaded or rate-limited right now (error {exc.code}); it still failed "
                           f"after {len(RETRY_DELAYS)} retries. Please try again in a minute.")
                else:
                    msg = f"⚠️ Gemini request failed: {exc}"
                history.append({"role": "assistant", "text": msg})
            st.rerun()

# ---------------------------------------------------------------------------
# Tab 6: method
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown(f"""
**Pipeline**

1. **Nutrition analysis** — each line is parsed (quantity, unit, ingredient), matched to a {len(db)}-food database
   (per-100 g composition, cup and piece weights) and converted to grams; nutrients are summed per recipe,
   per serving and per 100 g, and scored with Nutri-Score, FSA traffic lights and WHO goals.
2. **Substitution engine** — ingredients that dominate the goal's "bad" nutrients are flagged. Candidate edits
   come from a curated knowledge base of {len(kb.rules)} context-aware substitution rules (baking vs cooking,
   ratios, maximum replaceable fraction, culinary similarity), category reduction policies, and optionally
   data-driven candidates (same food group, similar nutrient profile).
3. **Optimisation** — a multiple-choice integer linear program picks one option per ingredient to minimise
   the goal objective plus λ × identity loss, subject to: minimum identity preservation, maximum number of
   changes, goal constraints (e.g. keep ≥85% protein when cutting calories), guards that stop other unhealthy
   nutrients rising by more than {int(100 * guard)}%, protection of signature ingredients and a stable yield.
   Solved exactly with HiGHS (`scipy.optimize.milp`).
4. **Evaluation** — nutritional deltas and health scores, independent preservation metrics, the Pareto
   trade-off curve and comparison against greedy and naive baselines.

**Goal objective:** {goal.describe_weights()}.

**Food databases used**

* **USDA FoodData Central (SR Legacy)**: 151 of the 164 foods are traced to an FDC record
  (`data/derived/usda_reference.csv`).
* **CulinaryDB** (45,749 recipes, 26 cuisines): ingredient co-occurrence (usage similarity, pairing fit) and
  cuisine prevalence.
* **FlavorDB** (936 ingredients, flavor molecules + descriptors): flavor similarity and flavor profiles.
* **DietRx**: literature associations of foods with cardiometabolic conditions (information only).
* **Ahn et al. (2011) flavor network**: independent compound data used to cross-check FlavorDB.

*Nutrient values are approximate (USDA FoodData Central–based, per raw ingredient; cooking losses ignored).
This is a research prototype, not dietary advice.*
""")
