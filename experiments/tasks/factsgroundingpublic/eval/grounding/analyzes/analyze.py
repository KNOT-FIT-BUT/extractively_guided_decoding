#!/usr/bin/env python3
"""
Deeper exploratory analysis of the grounding-step results, complementing
../evaluate.py's per-(model, config) evaluation.csv with:

  - per-domain / per-task-type / per-model breakdowns of quality_pass_rate
    and grounding_score, and the mirror image: per-config breakdown
    (aggregated over all models), so decoding-configuration effects can be
    compared independently of which model was used,
  - the same model / config breakdowns further split by task type (the
    `type` field, e.g. "Summarize", "Fact Finding", ...), as heatmaps (model x
    type, config x type) plus their underlying long-format CSVs,
  - the distribution of grounding_score values,
  - inter-judge agreement (raw agreement + Cohen's kappa) for both the
    quality gate and the grounding verdict, restricted to records where both
    judges produced a usable response,
  - judge coverage (how often each judge's response was missing/unparsable),
  - a small sample of 'not_supported' sentences (with rationale + excerpt)
    for manual/qualitative inspection.

Run from this directory:
    python3 analyze.py
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

GROUNDING_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GROUNDING_DIR))
from filter_quality import load_quality_verdicts  # noqa: E402
from parse_grounding import load_grounding_verdicts  # noqa: E402
from evaluate import parse_config_flags  # noqa: E402

MERGED_FILE = GROUNDING_DIR.parent / "merged_0_2_4_5_8_9_16.jsonl"
QUALITY_RESULTS = {
    "gpt-oss-20b": GROUNDING_DIR.parent / "quality" / "gpt-oss-20b" / "api_results.jsonl",
    "gemma-4-31B-it-AWQ": GROUNDING_DIR.parent / "quality" / "gemma-4-31B-it-AWQ" / "api_results.jsonl",
}
GROUNDING_RESULTS = {
    "gpt-oss-20b": GROUNDING_DIR / "gpt-oss-20b" / "api_results.jsonl",
    "gemma-4-31B-it-AWQ": GROUNDING_DIR / "gemma-4-31B-it-AWQ" / "api_results.jsonl",
}
OUT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = OUT_DIR / "plots"
JUDGES = list(QUALITY_RESULTS.keys())


def cohens_kappa(a, b):
    """a, b: lists of aligned boolean/categorical labels."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def plot_heatmap(pivot, title, out_path, row_labels=None, col_labels=None):
    """pivot: 2D array-like of grounding_score means (rows x cols), may contain NaN."""
    import numpy as np

    values = pivot.to_numpy(dtype=float)
    row_labels = row_labels if row_labels is not None else list(pivot.index)
    col_labels = col_labels if col_labels is not None else list(pivot.columns)

    fig, ax = plt.subplots(figsize=(1.1 * len(col_labels) + 3, 0.6 * len(row_labels) + 2))
    im = ax.imshow(values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="black", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="grounding_score (mean)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    print("Loading quality verdicts...", file=sys.stderr)
    quality_judges = {j: load_quality_verdicts(str(p)) for j, p in QUALITY_RESULTS.items()}
    print("Loading grounding verdicts...", file=sys.stderr)
    grounding_judges = {j: load_grounding_verdicts(str(p)) for j, p in GROUNDING_RESULTS.items()}

    rows = []
    config_id_by_number = {}
    print(f"Scanning {MERGED_FILE}...", file=sys.stderr)
    with open(MERGED_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            custom_id = str(d["id"])
            config_id_by_number.setdefault(d["config_number"], d["config_id"])

            q = {j: quality_judges[j].get(custom_id) for j in JUDGES}
            available_q = {j: v for j, v in q.items() if v is not None}
            quality_bool = any(v != "Major Issue(s)" for v in available_q.values())

            g = {j: grounding_judges[j].get(custom_id) for j in JUDGES}
            available_g = {j: v for j, v in g.items() if v is not None}
            if quality_bool and available_g:
                grounding_score = sum(available_g.values()) / len(available_g)
            elif quality_bool:
                grounding_score = 0.0
            else:
                grounding_score = 0.0

            rows.append({
                "id": custom_id,
                "model": d["model"],
                "config_number": d["config_number"],
                "domain": d.get("domain"),
                "type": d.get("type"),
                "high_level_type": d.get("high_level_type"),
                "quality_bool": quality_bool,
                **{f"quality_{j}": q[j] for j in JUDGES},
                "grounding_score": grounding_score,
                **{f"grounding_{j}": g[j] for j in JUDGES},
            })

    df = pd.DataFrame(rows)
    n_total = len(df)
    print(f"Loaded {n_total} records.", file=sys.stderr)

    # ---- Overall summary -------------------------------------------------
    summary_lines = []
    summary_lines.append(f"Total records: {n_total}")
    summary_lines.append(f"Overall quality_pass_rate: {df['quality_bool'].mean():.4f}")
    summary_lines.append(f"Overall grounding_score (mean over ALL records, quality-failed=0): {df['grounding_score'].mean():.4f}")
    summary_lines.append(f"Mean grounding_score among quality-passed records only: {df.loc[df['quality_bool'], 'grounding_score'].mean():.4f}")
    summary_lines.append("")

    # ---- Judge coverage ----------------------------------------------------
    coverage_rows = []
    for j in JUDGES:
        q_col = f"quality_{j}"
        g_col = f"grounding_{j}"
        coverage_rows.append({
            "judge": j,
            "quality_verdicts": df[q_col].notna().sum(),
            "quality_missing": df[q_col].isna().sum(),
            "quality_coverage": df[q_col].notna().mean(),
            "grounding_verdicts_among_quality_passed": df.loc[df["quality_bool"], g_col].notna().sum(),
            "grounding_missing_among_quality_passed": df.loc[df["quality_bool"], g_col].isna().sum(),
            "grounding_coverage_among_quality_passed": df.loc[df["quality_bool"], g_col].notna().mean(),
        })
    coverage_df = pd.DataFrame(coverage_rows)
    coverage_df.to_csv(OUT_DIR / "judge_coverage.csv", index=False)
    summary_lines.append("Judge coverage (how often each judge produced a usable verdict):")
    summary_lines.append(coverage_df.to_string(index=False))
    summary_lines.append("")

    # ---- Judge agreement: quality -----------------------------------------
    both_q = df.dropna(subset=[f"quality_{JUDGES[0]}", f"quality_{JUDGES[1]}"])
    q_a = (both_q[f"quality_{JUDGES[0]}"] != "Major Issue(s)").tolist()
    q_b = (both_q[f"quality_{JUDGES[1]}"] != "Major Issue(s)").tolist()
    q_agree = sum(1 for x, y in zip(q_a, q_b) if x == y) / len(q_a) if q_a else float("nan")
    q_kappa = cohens_kappa(q_a, q_b)
    q_confusion = pd.crosstab(
        pd.Series(q_a, name=f"{JUDGES[0]}_pass"),
        pd.Series(q_b, name=f"{JUDGES[1]}_pass"),
    )
    q_confusion.to_csv(OUT_DIR / "judge_agreement_quality_confusion.csv")
    summary_lines.append(f"Quality judge agreement (n={len(q_a)} records where both judges answered):")
    summary_lines.append(f"  raw agreement={q_agree:.4f}  cohen's kappa={q_kappa:.4f}")
    summary_lines.append(q_confusion.to_string())
    summary_lines.append("")

    # ---- Judge agreement: grounding (among quality-passed records) --------
    passed = df[df["quality_bool"]]
    both_g = passed.dropna(subset=[f"grounding_{JUDGES[0]}", f"grounding_{JUDGES[1]}"])
    g_a = both_g[f"grounding_{JUDGES[0]}"].tolist()
    g_b = both_g[f"grounding_{JUDGES[1]}"].tolist()
    g_agree = sum(1 for x, y in zip(g_a, g_b) if x == y) / len(g_a) if g_a else float("nan")
    g_kappa = cohens_kappa(g_a, g_b)
    g_confusion = pd.crosstab(
        pd.Series(g_a, name=f"{JUDGES[0]}_supported"),
        pd.Series(g_b, name=f"{JUDGES[1]}_supported"),
    )
    g_confusion.to_csv(OUT_DIR / "judge_agreement_grounding_confusion.csv")
    summary_lines.append(f"Grounding judge agreement (n={len(g_a)} quality-passed records where both judges answered):")
    summary_lines.append(f"  raw agreement={g_agree:.4f}  cohen's kappa={g_kappa:.4f}")
    summary_lines.append(g_confusion.to_string())
    summary_lines.append("")

    # ---- grounding_score distribution --------------------------------------
    dist = df["grounding_score"].value_counts().sort_index()
    dist_df = dist.rename("count").reset_index().rename(columns={"index": "grounding_score"})
    dist_df["fraction"] = dist_df["count"] / n_total
    dist_df.to_csv(OUT_DIR / "grounding_score_distribution.csv", index=False)
    summary_lines.append("grounding_score distribution (over ALL records):")
    summary_lines.append(dist_df.to_string(index=False))
    summary_lines.append("")

    # ---- Breakdown by model (aggregated across decoding configs) ----------
    by_model = df.groupby("model").agg(
        n=("id", "count"),
        quality_pass_rate=("quality_bool", "mean"),
        grounding_score=("grounding_score", "mean"),
    ).reset_index().sort_values("grounding_score", ascending=False)
    by_model.to_csv(OUT_DIR / "by_model.csv", index=False)

    # ---- Breakdown by decoding config (aggregated across all models) -------
    by_config = df.groupby("config_number").agg(
        n=("id", "count"),
        quality_pass_rate=("quality_bool", "mean"),
        grounding_score=("grounding_score", "mean"),
    ).reset_index().sort_values("config_number")
    flags_df = pd.DataFrame([
        {"config_number": cn, **parse_config_flags(config_id_by_number[cn])}
        for cn in by_config["config_number"]
    ])
    by_config = by_config.merge(flags_df, on="config_number")
    by_config.to_csv(OUT_DIR / "by_config.csv", index=False)

    # ---- Breakdown by domain / type / high_level_type ----------------------
    by_domain = df.groupby("domain").agg(
        n=("id", "count"),
        quality_pass_rate=("quality_bool", "mean"),
        grounding_score=("grounding_score", "mean"),
    ).reset_index().sort_values("grounding_score", ascending=False)
    by_domain.to_csv(OUT_DIR / "by_domain.csv", index=False)

    by_type = df.groupby("type").agg(
        n=("id", "count"),
        quality_pass_rate=("quality_bool", "mean"),
        grounding_score=("grounding_score", "mean"),
    ).reset_index().sort_values("grounding_score", ascending=False)
    by_type.to_csv(OUT_DIR / "by_type.csv", index=False)

    by_hlt = df.groupby("high_level_type").agg(
        n=("id", "count"),
        quality_pass_rate=("quality_bool", "mean"),
        grounding_score=("grounding_score", "mean"),
    ).reset_index().sort_values("grounding_score", ascending=False)
    by_hlt.to_csv(OUT_DIR / "by_high_level_type.csv", index=False)

    # ---- Breakdown by model x type, and by config x type -------------------
    type_order = df["type"].value_counts().index.tolist()

    by_model_type = df.groupby(["model", "type"]).agg(
        n=("id", "count"),
        quality_pass_rate=("quality_bool", "mean"),
        grounding_score=("grounding_score", "mean"),
    ).reset_index()
    by_model_type.to_csv(OUT_DIR / "by_model_type.csv", index=False)

    by_config_type = df.groupby(["config_number", "type"]).agg(
        n=("id", "count"),
        quality_pass_rate=("quality_bool", "mean"),
        grounding_score=("grounding_score", "mean"),
    ).reset_index()
    by_config_type.to_csv(OUT_DIR / "by_config_type.csv", index=False)

    # ---- Plots --------------------------------------------------------------
    PLOTS_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(by_model["model"], by_model["grounding_score"], color="#4C72B0")
    ax.set_ylabel("grounding_score (mean)")
    ax.set_title("Grounding score by response-generating model\n(averaged across all decoding configs)")
    ax.set_xticks(range(len(by_model)))
    ax.set_xticklabels(by_model["model"], rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "grounding_by_model.png", dpi=150)
    plt.close(fig)

    config_labels = [f"#{cn}" for cn in by_config["config_number"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(config_labels, by_config["grounding_score"], color="#4C72B0")
    ax.set_ylabel("grounding_score (mean)")
    ax.set_title("Grounding score by decoding config\n(averaged across all models)")
    ax.set_xticks(range(len(by_config)))
    ax.set_xticklabels(config_labels)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "grounding_by_config.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(by_config))
    width = 0.35
    ax.bar([i - width / 2 for i in x], by_config["quality_pass_rate"], width, label="quality_pass_rate", color="#C44E52")
    ax.bar([i + width / 2 for i in x], by_config["grounding_score"], width, label="grounding_score", color="#4C72B0")
    ax.set_xticks(list(x))
    ax.set_xticklabels(config_labels)
    ax.legend()
    ax.set_title("Quality pass rate vs. grounding score, by decoding config\n(averaged across all models)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "quality_vs_grounding_by_config.png", dpi=150)
    plt.close(fig)

    model_order = by_model["model"].tolist()
    pivot_model_type = (
        by_model_type.pivot(index="model", columns="type", values="grounding_score")
        .reindex(index=model_order, columns=type_order)
    )
    plot_heatmap(
        pivot_model_type,
        "Grounding score by model x task type",
        PLOTS_DIR / "grounding_heatmap_model_type.png",
    )

    config_order = by_config["config_number"].tolist()
    pivot_config_type = (
        by_config_type.pivot(index="config_number", columns="type", values="grounding_score")
        .reindex(index=config_order, columns=type_order)
    )
    plot_heatmap(
        pivot_config_type,
        "Grounding score by decoding config x task type\n(averaged across all models)",
        PLOTS_DIR / "grounding_heatmap_config_type.png",
        row_labels=[f"#{c}" for c in config_order],
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(by_domain["domain"], by_domain["grounding_score"], color="#55A868")
    ax.set_ylabel("grounding_score (mean)")
    ax.set_title("Grounding score by domain")
    ax.set_xticks(range(len(by_domain)))
    ax.set_xticklabels(by_domain["domain"], rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "grounding_by_domain.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(by_model))
    width = 0.35
    ax.bar([i - width / 2 for i in x], by_model["quality_pass_rate"], width, label="quality_pass_rate", color="#C44E52")
    ax.bar([i + width / 2 for i in x], by_model["grounding_score"], width, label="grounding_score", color="#4C72B0")
    ax.set_xticks(list(x))
    ax.set_xticklabels(by_model["model"], rotation=30, ha="right")
    ax.legend()
    ax.set_title("Quality pass rate vs. grounding score, by model")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "quality_vs_grounding_by_model.png", dpi=150)
    plt.close(fig)

    # ---- Sample not_supported sentences for qualitative review -------------
    print("Sampling not_supported sentence examples...", file=sys.stderr)
    examples = []
    rng = random.Random(0)
    for judge, path in GROUNDING_RESULTS.items():
        judge_examples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("error"):
                    continue
                try:
                    content = d["response"]["body"]["choices"][0]["message"]["content"]
                    evaluations = json.loads(content)["evaluations"]
                except (KeyError, IndexError, TypeError, json.JSONDecodeError):
                    continue
                for ev in evaluations:
                    if ev.get("label") == "not_supported":
                        judge_examples.append({
                            "judge": judge,
                            "custom_id": d["custom_id"],
                            "sentence": ev.get("sentence"),
                            "rationale": ev.get("rationale"),
                            "excerpt": ev.get("excerpt"),
                        })
        rng.shuffle(judge_examples)
        examples.extend(judge_examples[:10])

    with open(OUT_DIR / "not_supported_examples.jsonl", "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    summary_lines.append(f"Wrote {len(examples)} sampled not_supported examples to not_supported_examples.jsonl")
    summary_lines.append("")
    summary_lines.append("Per-model breakdown (see by_model.csv):")
    summary_lines.append(by_model.to_string(index=False))
    summary_lines.append("")
    summary_lines.append("Per-config breakdown, aggregated over all models (see by_config.csv):")
    summary_lines.append(by_config.to_string(index=False))
    summary_lines.append("")
    summary_lines.append(
        "Per-model x task-type and per-config x task-type breakdowns: see "
        "by_model_type.csv / by_config_type.csv and plots/grounding_heatmap_model_type.png / "
        "plots/grounding_heatmap_config_type.png"
    )
    summary_lines.append("")
    summary_lines.append("Per-domain breakdown (see by_domain.csv):")
    summary_lines.append(by_domain.to_string(index=False))

    summary_text = "\n".join(summary_lines)
    (OUT_DIR / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)
    print(f"\nAll analysis artifacts written to {OUT_DIR}", file=sys.stderr)


if __name__ == "__main__":
    main()
