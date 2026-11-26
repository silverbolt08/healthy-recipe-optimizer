"""Deliverable 4 - batch evaluation over all sample recipes, goals and methods.

Usage:  python evaluate.py            (writes results/ : CSV tables, PNG figures, summary.md)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from scipy.stats import spearmanr, wilcoxon  # noqa: E402

from recipe_optimizer import GOALS, OptimizerSettings, default_kb, load_sample_recipes, optimize, pareto_front  # noqa: E402
from recipe_optimizer.evaluation import batch_evaluate  # noqa: E402
from recipe_optimizer.evaluation import culinary_metrics  # noqa: E402
from recipe_optimizer.knowledge import KNOWLEDGE_PATH, CulinaryKnowledge, default_knowledge  # noqa: E402
from recipe_optimizer.optimizer import METHODS  # noqa: E402
from recipe_optimizer.substitution import SIMILARITY_MODELS  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
GRADE = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
METHOD_COLORS = {"ilp": "#2e9e4f", "greedy": "#4c78a8", "naive": "#e45756"}


def to_markdown(df: pd.DataFrame, index: bool = True) -> str:
    """Minimal markdown table (avoids the optional 'tabulate' dependency)."""
    if index:
        df = df.reset_index()
    cells = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cells(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def independent_typicality_check(recipes: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Is the hybrid model's cuisine-typicality gain real, or built in?

    The cuisine-fit term and the typicality metric both use CulinaryDB prevalence. Here the similarity
    is learned on one half of CulinaryDB and typicality is measured (a) on the other half and (b) on
    Ahn et al.'s separate 56k-recipe corpus; an ablation also drops the cuisine term."""
    d = KNOWLEDGE_PATH.parent
    train = d / "knowledge_train.json"
    models = {
        "expert": OptimizerSettings(similarity_model="expert"),
        "hybrid": OptimizerSettings(knowledge=CulinaryKnowledge(train)),
        "hybrid without cuisine term": OptimizerSettings(knowledge=CulinaryKnowledge(train, weights={"cuisine": 0})),
        "hybrid, flavor + usage only": OptimizerSettings(
            knowledge=CulinaryKnowledge(train, weights={"cuisine": 0, "pairing": 0})),
    }
    evals = {"held-out half of CulinaryDB": CulinaryKnowledge(d / "knowledge_test.json"),
             "Ahn et al. corpus": CulinaryKnowledge(d / "knowledge_ahn.json")}
    rows = []
    for rid, recipe in recipes.items():
        for gk, goal in GOALS.items():
            for name, st in models.items():
                res = optimize(recipe, goal, st)
                row = {"recipe": rid, "goal": gk, "model": name, "goal_improvement_pct": res.improvement}
                for ename, ek in evals.items():
                    row[ename] = culinary_metrics(res, ek)["cuisine_typicality_ratio"]
                rows.append(row)
    raw = pd.DataFrame(rows)
    base = raw[raw.model == "expert"].set_index(["recipe", "goal"])
    out = []
    for name in list(models)[1:]:
        m = raw[raw.model == name].set_index(["recipe", "goal"])
        for col in ("goal_improvement_pct", *evals):
            diff = (m[col] - base[col]).dropna()
            nz = diff[diff.abs() > 1e-9]
            out.append({"model": name, "measure": "goal improvement %" if col == "goal_improvement_pct"
                        else f"cuisine typicality on {col}", "model_mean": m[col].mean(), "expert_mean": base[col].mean(),
                        "better": int((diff > 1e-9).sum()), "worse": int((diff < -1e-9).sum()),
                        "wilcoxon_p": wilcoxon(nz).pvalue if len(nz) > 5 else float("nan")})
    return raw, pd.DataFrame(out)


def main() -> None:
    """Run the full evaluation and write tables, figures and summary.md to results/."""
    OUT.mkdir(exist_ok=True)
    recipes = load_sample_recipes()
    settings = OptimizerSettings()  # defaults: P_min 0.75, K 4, lambda 0.3, hybrid similarity
    df = batch_evaluate(recipes, list(GOALS.values()), settings)
    df["grade_gain"] = df["nutriscore_grade_before"].map(GRADE) - df["nutriscore_grade_after"].map(GRADE)
    df.to_csv(OUT / "evaluation_all.csv", index=False)

    agg = {
        "goal_improvement_pct": "mean", "identity_preservation": "mean", "ingredient_jaccard": "mean",
        "mass_overlap": "mean", "food_group_cosine": "mean", "flavor_retention": "mean",
        "cuisine_typicality_ratio": "mean", "n_changes": "mean", "grade_gain": "mean", "solve_ms": "mean",
    }
    by_method = df.groupby("method").agg(agg).reindex(list(METHODS))
    by_goal = df[df.method == "ilp"].groupby("goal").agg(agg).reindex(list(GOALS))
    ilp = df[df.method == "ilp"]
    by_method.to_csv(OUT / "summary_by_method.csv")
    by_goal.to_csv(OUT / "summary_by_goal_ilp.csv")

    # Figure 1: improvement vs preservation for every recipe x goal, per method
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, marker in (("naive", "o"), ("ilp", "o"), ("greedy", "x")):
        sub = df[df.method == m]
        ax.scatter(100 * sub["identity_preservation"], sub["goal_improvement_pct"], s=24, alpha=0.7,
                   label=METHODS[m], color=METHOD_COLORS[m], marker=marker)
    ax.axvline(75, ls=":", color="grey")
    ax.set_xlabel("Identity preservation (%)")
    ax.set_ylabel("Goal improvement (%)")
    ax.set_title("Nutritional improvement vs. recipe identity (14 recipes x 7 goals)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_tradeoff_scatter.png", dpi=150)
    plt.close(fig)

    # Figure 2: mean improvement per goal (ILP)
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [GOALS[g].label for g in by_goal.index]
    ax.barh(labels, by_goal["goal_improvement_pct"], color="#2e9e4f")
    ax.set_xlabel("Mean goal improvement (%)")
    ax.set_title("ILP optimiser: mean improvement by goal")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "fig_improvement_by_goal.png", dpi=150)
    plt.close(fig)

    # Figure 3: Pareto fronts for three showcase cases
    cases = [("chocolate_chip_cookies", "low_sugar"), ("butter_chicken", "low_calorie"),
             ("mac_and_cheese", "low_sat_fat"), ("fettuccine_alfredo", "balanced")]
    fig, ax = plt.subplots(figsize=(7, 5))
    fronts = []
    for rid, gk in cases:
        front = pareto_front(recipes[rid], GOALS[gk], OptimizerSettings(max_changes=None))
        eff = front[front["pareto_efficient"]].sort_values("preservation")
        eff = eff.assign(recipe=recipes[rid].title, goal=gk)
        fronts.append(eff)
        ax.step(100 * eff["preservation"], eff["improvement"], where="post", marker="o", ms=3,
                label=f"{recipes[rid].title} - {GOALS[gk].label}")
    ax.invert_xaxis()
    ax.set_xlabel("Identity preservation (%)")
    ax.set_ylabel("Goal improvement (%)")
    ax.set_title("Pareto fronts (epsilon-constraint, no change limit)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pareto_fronts.png", dpi=150)
    plt.close(fig)
    pd.concat(fronts).to_csv(OUT / "pareto_fronts.csv", index=False)

    # Similarity models (ILP): expert rules vs. expert + database evidence vs. database only
    sim_rows = []
    for model in SIMILARITY_MODELS:
        d = batch_evaluate(recipes, list(GOALS.values()), OptimizerSettings(similarity_model=model), methods=("ilp",))
        d["model"] = model
        sim_rows.append(d)
    sim = pd.concat(sim_rows)
    sim.to_csv(OUT / "similarity_models_raw.csv", index=False)
    sim_cols = ["goal_improvement_pct", "ingredient_jaccard", "mass_overlap", "flavor_retention",
                "cuisine_typicality_ratio", "pairing_coherence_change", "n_changes"]
    by_model = sim.groupby("model")[sim_cols].mean().reindex(list(SIMILARITY_MODELS))
    by_model.to_csv(OUT / "summary_by_similarity_model.csv")
    e = sim[sim.model == "expert"].reset_index(drop=True)
    h = sim[sim.model == "hybrid"].reset_index(drop=True)
    paired = []
    for c in sim_cols[:-1]:
        diff = (h[c] - e[c]).dropna()
        nz = diff[diff.abs() > 1e-9]
        paired.append({"metric": c, "mean_diff_hybrid_minus_expert": diff.mean(), "hybrid_better": int((diff > 1e-9).sum()),
                       "hybrid_worse": int((diff < -1e-9).sum()),
                       "wilcoxon_p": wilcoxon(nz).pvalue if len(nz) > 5 else float("nan")})
    paired = pd.DataFrame(paired)

    # Do the databases agree with the expert similarity scores of the curated rules?
    know = default_knowledge()
    kb = default_kb()
    validation = []
    for name, fn in (("FlavorDB flavor similarity", know.flavor_similarity),
                     ("CulinaryDB usage similarity", know.context_similarity)):
        pairs = [(r.similarity, fn(r.original, r.substitute)) for r in kb.rules]
        pairs = [x for x in pairs if x[1] is not None]
        rho, pval = spearmanr([a for a, _ in pairs], [b for _, b in pairs])
        validation.append({"signal": name, "rules": len(pairs), "spearman_rho": rho, "p_value": pval})
    validation.append({"signal": "Ahn et al. compounds vs FlavorDB molecules (ingredient pairs)",
                       "rules": know.crosscheck.get("pairs"), "spearman_rho": know.crosscheck.get("spearman"),
                       "p_value": float("nan")})
    validation = pd.DataFrame(validation)
    validation.to_csv(OUT / "database_validation.csv", index=False)
    indep_raw, indep = independent_typicality_check(recipes)
    indep_raw.to_csv(OUT / "independent_check_raw.csv", index=False)
    indep.to_csv(OUT / "independent_check.csv", index=False)

    # Markdown summary
    fmt = lambda d: to_markdown(d.round(3))  # noqa: E731
    best = ilp.sort_values("goal_improvement_pct", ascending=False).head(10)
    lines = [
        "# Evaluation summary", "",
        f"{len(recipes)} recipes x {len(GOALS)} goals x {len(METHODS)} methods = {len(df)} runs. "
        "Settings: minimum identity preservation 0.75, at most 4 changes, lambda 0.3.", "",
        "## By method", "", fmt(by_method), "",
        "## By goal (ILP)", "", fmt(by_goal), "",
        "## Nutri-Score grade changes (ILP)", "",
        f"- improved: {(ilp.grade_gain > 0).sum()} / {len(ilp)} runs",
        f"- unchanged: {(ilp.grade_gain == 0).sum()}",
        f"- worse: {(ilp.grade_gain < 0).sum()}", "",
        "## Culinary similarity model (ILP)", "",
        "Expert = curated rule scores only; hybrid = mean of the expert score and the database evidence "
        "(FlavorDB flavor, CulinaryDB usage, pairing and cuisine fit); data = database evidence only.", "",
        fmt(by_model), "",
        "Paired comparison, hybrid vs expert over the 98 recipe x goal runs (Wilcoxon signed-rank):", "",
        paired.round(4).pipe(to_markdown, index=False), "",
        "## Database validation", "",
        "Spearman correlation between the database-derived similarity of each curated substitution and "
        "its expert similarity score:", "",
        validation.round(4).pipe(to_markdown, index=False), "",
        "## Independent check of cuisine typicality", "",
        "Similarity learned on one half of CulinaryDB; typicality measured on the other half and on Ahn et "
        "al.'s separate recipe corpus. Paired against the expert model (Wilcoxon signed-rank):", "",
        indep.round(4).pipe(to_markdown, index=False), "",
        "## Largest improvements (ILP)", "",
        best[["recipe", "goal", "goal_improvement_pct", "identity_preservation", "nutriscore_grade_before",
              "nutriscore_grade_after", "changes"]].round(3).pipe(to_markdown, index=False), "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:22]))
    print(f"\nWrote results to {OUT}")


if __name__ == "__main__":
    main()
