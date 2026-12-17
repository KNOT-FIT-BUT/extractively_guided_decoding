"""Analysis of LLM-judge quality evaluations (Instruction Following rubric).

Run: python analyze.py
Reads api_results.jsonl from each judge folder (../<judge_name>/), writes
figures + a summary report into ./output/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import cohen_kappa_score

QUALITY_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(QUALITY_DIR))
from output_format import OutputFormat  # noqa: E402

ANALYZES_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ANALYZES_DIR / "output"
FIG_DIR = OUTPUT_DIR / "figures"

JUDGES = ["gemma-4-31B-it-AWQ", "gpt-oss-20b"]

CLASS_ORDER = ["No Issues", "Minor Issue(s)", "Major Issue(s)"]
# The three verdict classes map naturally onto a good/warning/critical status scale.
STATUS_COLORS = {
    "No Issues": "#0ca30c",
    "Minor Issue(s)": "#fab219",
    "Major Issue(s)": "#d03b3b",
}

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID_COLOR = "#e1e0d9"
BASELINE_COLOR = "#c3c2b7"
SURFACE = "#fcfcfb"

# Fixed order so a given generation model / config / judge always gets the same
# color across every chart (color follows the entity, not its rank in a chart).
GENERATION_MODELS = [
    "Qwen_Qwen2.5-0.5B-Instruct",
    "meta-llama_Llama-3.2-3B-Instruct",
    "Qwen_Qwen3.5-9B",
    "google_gemma-4-31B-it-qat-q4_0-unquantized",
    "openai_gpt-oss-20b",
    "meta-llama_Llama-3.3-70B-Instruct",
]
GEN_MODEL_COLORS = dict(zip(GENERATION_MODELS, CATEGORICAL))
JUDGE_COLORS = dict(zip(JUDGES, CATEGORICAL))

SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


def display_name(generation_model: str) -> str:
    return generation_model.replace("_", "/", 1)


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE_COLOR)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.title.set_color(INK_PRIMARY)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def parse_custom_id(custom_id: str):
    generation_model, config_number, record_number = custom_id.rsplit("_", 2)
    return generation_model, config_number, record_number


def load_judge(judge_name: str) -> pd.DataFrame:
    path = QUALITY_DIR / judge_name / "api_results.jsonl"
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            generation_model, config_number, record_number = parse_custom_id(rec["custom_id"])
            message = rec["response"]["body"]["choices"][0]["message"]
            usage = rec["response"]["body"]["usage"]
            content = message["content"]
            reasoning = message.get("reasoning") or ""

            label = None
            parse_ok = True
            try:
                label = OutputFormat(**json.loads(content)).instruction_following
            except (json.JSONDecodeError, ValidationError, TypeError):
                parse_ok = False

            details = usage.get("completion_tokens_details") or {}
            rows.append(
                {
                    "judge": judge_name,
                    "generation_model": generation_model,
                    "config_number": config_number,
                    "record_number": record_number,
                    "label": label,
                    "parse_ok": parse_ok,
                    "reasoning_words": len(reasoning.split()),
                    "reasoning_chars": len(reasoning),
                    "reasoning_tokens_reported": details.get("reasoning_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                }
            )
    return pd.DataFrame(rows)


def pct_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    counts = df.groupby([group_col, "label"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=CLASS_ORDER, fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0) * 100


def plot_class_distribution_overall(df: pd.DataFrame):
    fig, axes = plt.subplots(1, len(JUDGES), figsize=(9, 4.2), sharey=True)
    for ax, judge in zip(axes, JUDGES):
        sub = df[df["judge"] == judge]
        counts = sub["label"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        pct = counts / counts.sum() * 100
        bars = ax.bar(CLASS_ORDER, pct.values, color=[STATUS_COLORS[c] for c in CLASS_ORDER],
                       width=0.6, zorder=3)
        for bar, value in zip(bars, pct.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                     f"{value:.1f}%", ha="center", va="bottom", fontsize=9, color=INK_PRIMARY)
        ax.set_title(judge, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 100)
        style_axes(ax)
        ax.set_xticks(range(len(CLASS_ORDER)))
        ax.set_xticklabels(CLASS_ORDER, rotation=10)
    axes[0].set_ylabel("% of judged responses")
    fig.suptitle("Instruction-Following verdict distribution, per judge", fontsize=12, color=INK_PRIMARY)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "class_distribution_overall.png", dpi=150)
    plt.close(fig)


def plot_stacked_by_group(df: pd.DataFrame, group_col: str, order, label_fn, filename: str, title: str):
    fig, axes = plt.subplots(1, len(JUDGES), figsize=(11, 0.55 * len(order) + 1.8), sharey=True)
    for ax, judge in zip(axes, JUDGES):
        sub = df[df["judge"] == judge]
        pct = pct_table(sub, group_col).reindex(order)
        left = np.zeros(len(order))
        for cls in CLASS_ORDER:
            values = pct[cls].values
            ax.barh(range(len(order)), values, left=left, color=STATUS_COLORS[cls],
                     edgecolor=SURFACE, linewidth=1.2, height=0.7, label=cls, zorder=3)
            left += values
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([label_fn(o) for o in order], fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_title(judge, fontsize=10, fontweight="bold")
        style_axes(ax)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel("% of judged responses")
    axes[1].set_xlabel("% of judged responses")
    handles = [plt.Rectangle((0, 0), 1, 1, color=STATUS_COLORS[c]) for c in CLASS_ORDER]
    fig.legend(handles, CLASS_ORDER, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=12, color=INK_PRIMARY, y=1.08)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_reasoning_hist(df: pd.DataFrame):
    fig, axes = plt.subplots(1, len(JUDGES), figsize=(10, 4), sharex=True, sharey=True)
    max_words = df["reasoning_words"].quantile(0.99)
    bins = np.linspace(0, max_words, 40)
    for ax, judge in zip(axes, JUDGES):
        sub = df[df["judge"] == judge]["reasoning_words"]
        ax.hist(sub.clip(upper=max_words), bins=bins, color=JUDGE_COLORS[judge], zorder=3)
        mean_v, median_v = sub.mean(), sub.median()
        ax.axvline(mean_v, color=INK_PRIMARY, linestyle="--", linewidth=1.2, zorder=4)
        ax.text(mean_v, ax.get_ylim()[1], f" mean={mean_v:.0f}\n median={median_v:.0f}",
                fontsize=8, color=INK_PRIMARY, va="top")
        ax.set_title(judge, fontsize=10, fontweight="bold")
        ax.set_xlabel("reasoning length (words)")
        style_axes(ax)
    axes[0].set_ylabel("number of judged responses")
    fig.suptitle("Distribution of judge reasoning length", fontsize=12, color=INK_PRIMARY)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reasoning_length_histogram.png", dpi=150)
    plt.close(fig)


def boxplot_by_group(ax, sub: pd.DataFrame, group_col: str, order, colors, label_fn=lambda x: x):
    data = [sub.loc[sub[group_col] == g, "reasoning_words"].values for g in order]
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=False,
                     medianprops=dict(color=INK_PRIMARY, linewidth=1.5))
    for patch, g in zip(bp["boxes"], order):
        patch.set_facecolor(colors[g])
        patch.set_edgecolor(INK_SECONDARY)
        patch.set_alpha(0.85)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([label_fn(g) for g in order], fontsize=9)


def plot_reasoning_by_class(df: pd.DataFrame):
    fig, axes = plt.subplots(1, len(JUDGES), figsize=(9, 4), sharex=True)
    for ax, judge in zip(axes, JUDGES):
        sub = df[df["judge"] == judge]
        boxplot_by_group(ax, sub, "label", CLASS_ORDER, STATUS_COLORS)
        ax.set_title(judge, fontsize=10, fontweight="bold")
        ax.set_xlabel("reasoning length (words)")
        style_axes(ax)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Reasoning length by verdict", fontsize=12, color=INK_PRIMARY)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reasoning_length_by_class.png", dpi=150)
    plt.close(fig)


def plot_reasoning_by_generation_model(df: pd.DataFrame):
    fig, axes = plt.subplots(1, len(JUDGES), figsize=(10, 5), sharex=True)
    for ax, judge in zip(axes, JUDGES):
        sub = df[df["judge"] == judge]
        boxplot_by_group(ax, sub, "generation_model", GENERATION_MODELS, GEN_MODEL_COLORS, display_name)
        ax.set_title(judge, fontsize=10, fontweight="bold")
        ax.set_xlabel("reasoning length (words)")
        style_axes(ax)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Reasoning length by generation model (whose output is being judged)", fontsize=11, color=INK_PRIMARY)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reasoning_length_by_generation_model.png", dpi=150)
    plt.close(fig)


def plot_reasoning_by_config(df: pd.DataFrame, config_order, config_colors):
    fig, axes = plt.subplots(1, len(JUDGES), figsize=(9, 4), sharex=True)
    for ax, judge in zip(axes, JUDGES):
        sub = df[df["judge"] == judge]
        boxplot_by_group(ax, sub, "config_number", config_order, config_colors, lambda c: f"config {c}")
        ax.set_title(judge, fontsize=10, fontweight="bold")
        ax.set_xlabel("reasoning length (words)")
        style_axes(ax)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Reasoning length by decoding config", fontsize=12, color=INK_PRIMARY)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reasoning_length_by_config.png", dpi=150)
    plt.close(fig)


def plot_confusion_and_agreement(df: pd.DataFrame):
    wide = df.pivot_table(index=["generation_model", "config_number", "record_number"],
                           columns="judge", values="label", aggfunc="first")
    wide = wide.dropna(subset=JUDGES)
    j1, j2 = JUDGES
    matrix = pd.crosstab(wide[j1], wide[j2]).reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(matrix.values, cmap=SEQUENTIAL_BLUE)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_ORDER, rotation=20, ha="right")
    ax.set_yticklabels(CLASS_ORDER)
    ax.set_xlabel(j2)
    ax.set_ylabel(j1)
    total = matrix.values.sum()
    vmax = matrix.values.max()
    for i in range(3):
        for j in range(3):
            v = matrix.values[i, j]
            color = SURFACE if v > vmax * 0.6 else INK_PRIMARY
            ax.text(j, i, f"{v}\n({v / total * 100:.1f}%)", ha="center", va="center",
                    fontsize=9, color=color)
    ax.set_title("Judge agreement: verdict counts", fontsize=11, color=INK_PRIMARY)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="count")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "judge_agreement_confusion_matrix.png", dpi=150)
    plt.close(fig)

    agree = (wide[j1] == wide[j2])
    by_model = agree.groupby(level="generation_model").mean().reindex(GENERATION_MODELS) * 100
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar([display_name(m) for m in GENERATION_MODELS], by_model.values,
                  color=[GEN_MODEL_COLORS[m] for m in GENERATION_MODELS], zorder=3)
    for bar, value in zip(bars, by_model.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{value:.1f}%",
                ha="center", va="bottom", fontsize=9, color=INK_PRIMARY)
    ax.set_ylabel("exact verdict agreement between judges (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Agreement between {j1} and {j2}, by generation model", fontsize=11, color=INK_PRIMARY)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "judge_agreement_by_generation_model.png", dpi=150)
    plt.close(fig)

    return wide, matrix


def write_summary(df: pd.DataFrame, wide: pd.DataFrame, matrix: pd.DataFrame):
    lines = ["# Facts Grounding quality-judge analysis", ""]
    lines.append(f"Total judged records per judge: **{len(df) // len(JUDGES)}** "
                 f"({len(GENERATION_MODELS)} generation models x {df['config_number'].nunique()} decoding configs).")
    lines.append("")

    lines.append("## Verdict distribution (% of records)")
    lines.append("")
    header = "| judge | " + " | ".join(CLASS_ORDER) + " | parse errors |"
    sep = "|---" * (len(CLASS_ORDER) + 2) + "|"
    lines += [header, sep]
    for judge in JUDGES:
        sub = df[df["judge"] == judge]
        parsed_sub = sub[sub["parse_ok"]]
        counts = parsed_sub["label"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        pct = counts / len(parsed_sub) * 100
        n_bad = (~sub["parse_ok"]).sum()
        lines.append(f"| {judge} | " + " | ".join(f"{p:.1f}%" for p in pct.values) + f" | {n_bad} |")
    lines.append("")

    lines.append("## Reasoning length in words (mean / median / std)")
    lines.append("")
    lines.append("| judge | mean | median | std |")
    lines.append("|---|---|---|---|")
    for judge in JUDGES:
        s = df.loc[df["judge"] == judge, "reasoning_words"]
        lines.append(f"| {judge} | {s.mean():.1f} | {s.median():.1f} | {s.std():.1f} |")
    lines.append("")

    j1, j2 = JUDGES
    y_true = wide[j1].map({c: i for i, c in enumerate(CLASS_ORDER)})
    y_pred = wide[j2].map({c: i for i, c in enumerate(CLASS_ORDER)})
    kappa_unweighted = cohen_kappa_score(y_true, y_pred)
    kappa_linear = cohen_kappa_score(y_true, y_pred, weights="linear")
    exact_agreement = (wide[j1] == wide[j2]).mean() * 100

    lines.append("## Cross-judge agreement")
    lines.append("")
    lines.append(f"- Exact agreement: **{exact_agreement:.1f}%** of {len(wide)} shared records")
    lines.append(f"- Cohen's kappa (unweighted): **{kappa_unweighted:.3f}**")
    lines.append(f"- Cohen's kappa (linear-weighted, respects No < Minor < Major ordering): **{kappa_linear:.3f}**")
    lines.append("")
    lines.append(f"Confusion matrix ({j1} rows vs {j2} columns):")
    lines.append("")
    lines.append("| | " + " | ".join(CLASS_ORDER) + " |")
    lines.append("|---" * (len(CLASS_ORDER) + 1) + "|")
    for cls in CLASS_ORDER:
        lines.append(f"| {cls} | " + " | ".join(str(v) for v in matrix.loc[cls].values) + " |")
    lines.append("")

    lines.append("## Figures")
    lines.append("")
    for f in sorted(FIG_DIR.glob("*.png")):
        lines.append(f"- figures/{f.name}")
    lines.append("")

    (OUTPUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    print("Loading judge outputs...")
    df = pd.concat([load_judge(j) for j in JUDGES], ignore_index=True)
    df.to_csv(OUTPUT_DIR / "combined_results.csv", index=False)
    print(f"Loaded {len(df)} rows total.")

    parsed = df[df["parse_ok"]].copy()
    config_order = sorted(parsed["config_number"].unique(), key=int)
    config_colors = dict(zip(config_order, CATEGORICAL))

    print("Plotting class distributions...")
    plot_class_distribution_overall(parsed)
    plot_stacked_by_group(parsed, "generation_model", GENERATION_MODELS, display_name,
                           "class_distribution_by_generation_model.png",
                           "Verdict distribution by generation model (whose output is being judged)")
    plot_stacked_by_group(parsed, "config_number", config_order, lambda c: f"config {c}",
                           "class_distribution_by_config.png",
                           "Verdict distribution by decoding config")

    print("Plotting reasoning-length charts...")
    plot_reasoning_hist(df)
    plot_reasoning_by_class(parsed)
    plot_reasoning_by_generation_model(df)
    plot_reasoning_by_config(df, config_order, config_colors)

    print("Plotting judge agreement...")
    wide, matrix = plot_confusion_and_agreement(parsed)

    print("Writing summary.md...")
    write_summary(df, wide, matrix)

    print(f"Done. See {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
