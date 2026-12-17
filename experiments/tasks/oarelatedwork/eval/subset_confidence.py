#!/usr/bin/env python3
"""
Estimates how confidence intervals of the judge score shrink with the portion of the dataset used.

It takes the judge results (raw OpenAI batch api_results.jsonl or converted {"custom_id", "content"} records), computes a per-sample score
(ratio of statements classified as "True"; judge errors
are handled according to --judge-errors and listed in judge_errors.jsonl) and for 10 %, 20 %, ...,
100 % of data reports:

    * nested subset: a fixed seeded permutation of samples is created and the first k % are taken, so every smaller
      subset is contained in every larger one. This is the subset you would actually use. Its mean, t-based CI and
      bootstrap CI are reported and its ids are saved.
    * random subsets: many random subsets of the same size are drawn to show how far a subset mean typically lies from
      the full-data mean (empirical 95 % range of the deviation).

Optionally, for a --target-margin it reports the minimal number of samples to reach the given CI half-width.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

try:
    import json_repair

    def parse_content(s: str):
        return json_repair.loads(s)
except ImportError:
    def parse_content(s: str):
        return json.loads(s)


JUDGE_ERRORS = ("api_error", "unparsable", "truncated")


def load_scores(results_path: Path, positive_labels: set[str], empty_score: float | None, judge_errors: str):
    """
    Loads judge results and computes per-sample score.

    Score of a sample is the ratio of statements whose classification is in positive_labels. Statements without
    classification count in the denominator (same as the original convert_results.py).

    Judge errors are: api_error (request failed), unparsable (content is not JSON with statements), truncated
    (generation hit max tokens, typically degenerate repetition, so only part of the statements is present).

    :param results_path: path to judge results in jsonl format
    :param positive_labels: lower-cased classifications counted as correct
    :param empty_score: score assigned to samples without statements, None means skip such samples
    :param judge_errors: how to treat judge errors:
        skip - leave the sample out
        zero - score 0
        partial - score whatever was parsed (what the original convert_results.py does); errors without any
            parsed content are skipped
    :return: list of custom ids, numpy array of scores, and dict mapping status -> list of custom ids
    """
    ids, scores = [], []
    status_ids = {s: [] for s in ("ok", "empty") + JUDGE_ERRORS}
    with open(results_path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            cid = record.get("custom_id", str(line_idx))
            status, statements = "ok", None
            try:
                if "content" in record:
                    raw_content = record["content"]
                else:  # raw OpenAI batch output
                    if record.get("error"):
                        raise RuntimeError(record["error"])
                    choice = record["response"]["body"]["choices"][0]
                    if choice.get("finish_reason") == "length":
                        status = "truncated"
                    raw_content = choice["message"]["content"]
            except Exception:
                status = "api_error"
            else:
                try:
                    statements = parse_content(raw_content)["statements"]
                    if not isinstance(statements, list):
                        raise TypeError("statements is not a list")
                except Exception:
                    status, statements = "unparsable", None

            if status == "ok" and len(statements) == 0:
                status = "empty"
            status_ids[status].append(cid)

            if status in JUDGE_ERRORS:
                if judge_errors == "skip" or (judge_errors == "partial" and not statements):
                    continue
                if judge_errors == "zero":
                    ids.append(cid)
                    scores.append(0.0)
                    continue

            if not statements:
                if empty_score is None:
                    continue
                score = empty_score
            else:
                n_pos = sum(
                    1 for s in statements
                    if isinstance(s, dict) and str(s.get("classification", "")).lower().strip() in positive_labels
                )
                score = n_pos / len(statements)

            ids.append(cid)
            scores.append(score)

    total = sum(len(v) for v in status_ids.values())
    n_err = sum(len(status_ids[s]) for s in JUDGE_ERRORS)
    print(f"Records: {total}, " + ", ".join(f"{k}: {len(v)}" for k, v in status_ids.items())
          + f" | judge error rate: {n_err / max(total, 1):.1%} (policy: {judge_errors})", file=sys.stderr)
    print(f"Samples used for the analysis: {len(scores)}", file=sys.stderr)
    return ids, np.array(scores, dtype=float), status_ids


def t_half_width(x: np.ndarray, confidence: float) -> float:
    if len(x) < 2:
        return float("nan")
    se = x.std(ddof=1) / math.sqrt(len(x))
    return stats.t.ppf(0.5 + confidence / 2, df=len(x) - 1) * se


def bootstrap_ci(x: np.ndarray, confidence: float, n_resamples: int, rng: np.random.Generator):
    if len(x) < 2:
        return float("nan"), float("nan")
    means = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    alpha = (1 - confidence) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def required_n(std: float, margin: float, confidence: float, population: int | None = None) -> int:
    """
    Minimal sample size for CI half-width <= margin (normal approximation).
    With population given the finite population correction is applied (margin w.r.t. the full-data mean).
    """
    z = stats.norm.ppf(0.5 + confidence / 2)
    n0 = (z * std / margin) ** 2
    if population is not None:
        n0 = n0 / (1 + (n0 - 1) / population)
    return math.ceil(n0)


def plot(rows: list[dict], full_mean: float, confidence: float, target_margin: float | None, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c_main, c_second = "#2a78d6", "#eb6834"
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"

    pct = [r["fraction"] * 100 for r in rows]
    mean = np.array([r["mean"] for r in rows])
    hw = np.array([r["t_half_width"] for r in rows])
    dev_lo = np.array([r["rand_dev_lo"] for r in rows])
    dev_hi = np.array([r["rand_dev_hi"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(muted)
        ax.tick_params(colors=muted)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xticks(pct)
        ax.set_xlabel("Portion of data [%]", color=ink)

    cl = int(round(confidence * 100))
    ax1.fill_between(pct, full_mean + dev_lo, full_mean + dev_hi, color=c_second, alpha=0.18, linewidth=0,
                     label=f"Random subsets, {cl}% range")
    ax1.errorbar(pct, mean, yerr=hw, color=c_main, linewidth=2, marker="o", markersize=6, capsize=4,
                 label=f"Nested subset mean ± {cl}% CI")
    ax1.axhline(full_mean, color=muted, linestyle="--", linewidth=1, label="Full-data mean")
    ax1.set_ylabel("Score (ratio of True statements)", color=ink)
    ax1.set_title("Score estimate by subset size", color=ink, loc="left")
    ax1.legend(frameon=False, labelcolor=ink)

    ax2.plot(pct, hw, color=c_main, linewidth=2, marker="o", markersize=6,
             label=f"{cl}% CI half-width (generalization)")
    ax2.plot(pct, (dev_hi - dev_lo) / 2, color=c_second, linewidth=2, marker="s", markersize=6,
             label="Deviation from full-data mean")
    if target_margin is not None:
        ax2.axhline(target_margin, color=muted, linestyle=":", linewidth=1, label=f"Target margin {target_margin}")
    ax2.set_ylim(bottom=0)
    ax2.set_ylabel("Half-width", color=ink)
    ax2.set_title("Uncertainty by subset size", color=ink, loc="left")
    ax2.legend(frameon=False, labelcolor=ink)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Plot saved to {out_path}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="Judge results in jsonl format (custom_id, content).")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("subset_analysis"),
                        help="Output directory for table, plot and subset ids.")
    parser.add_argument("--fractions", type=float, nargs="+",
                        default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42, help="Seed for the nested subset permutation.")
    parser.add_argument("--n-resamples", type=int, default=5000,
                        help="Number of bootstrap resamples and random subsets per fraction.")
    parser.add_argument("--positive-labels", nargs="+", default=["true"],
                        help="Classifications counted as correct (case-insensitive). "
                             "E.g. add 'true, but wrong citation'.")
    parser.add_argument("--empty-score", default="1.0",
                        help="Score for samples with no statements, or 'skip' to drop them.")
    parser.add_argument("--judge-errors", choices=["skip", "zero", "partial"], default="skip",
                        help="How to score samples where the judge failed (API error, unparsable, truncated output): "
                             "skip them, score them 0, or score the partially parsed statements as the original "
                             "convert_results.py does.")
    parser.add_argument("--target-margin", type=float, default=None,
                        help="Desired CI half-width (e.g. 0.01); reports the minimal number of samples to reach it.")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    empty_score = None if args.empty_score == "skip" else float(args.empty_score)
    ids, scores, status_ids = load_scores(args.results, {l.lower().strip() for l in args.positive_labels}, empty_score,
                                          args.judge_errors)
    n_total = len(scores)
    if n_total < 2:
        print("Error: not enough samples.", file=sys.stderr)
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "judge_errors.jsonl", "w", encoding="utf-8") as f:
        for status in JUDGE_ERRORS:
            for cid in status_ids[status]:
                f.write(json.dumps({"custom_id": cid, "status": status}) + "\n")
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_total)
    full_mean = float(scores.mean())
    full_std = float(scores.std(ddof=1))
    alpha = (1 - args.confidence) / 2

    rows = []
    for frac in sorted(args.fractions):
        n = max(2, min(n_total, round(frac * n_total)))
        sel = perm[:n]
        x = scores[sel]
        hw = t_half_width(x, args.confidence)
        b_lo, b_hi = bootstrap_ci(x, args.confidence, args.n_resamples, rng)

        # how far does a random subset of this size fall from the full-data mean
        rand_means = np.array([scores[rng.choice(n_total, size=n, replace=False)].mean()
                               for _ in range(args.n_resamples)])
        dev = rand_means - full_mean

        rows.append({
            "fraction": frac,
            "n": n,
            "mean": float(x.mean()),
            "std": float(x.std(ddof=1)),
            "t_half_width": hw,
            "t_ci_lo": float(x.mean() - hw),
            "t_ci_hi": float(x.mean() + hw),
            "boot_ci_lo": b_lo,
            "boot_ci_hi": b_hi,
            "diff_to_full": float(x.mean() - full_mean),
            "rand_dev_lo": float(np.quantile(dev, alpha)),
            "rand_dev_hi": float(np.quantile(dev, 1 - alpha)),
        })

        with open(args.out_dir / f"subset_{round(frac * 100):03d}.jsonl", "w", encoding="utf-8") as f:
            for i in sorted(sel, key=lambda i: int(ids[i].rsplit("_", 1)[1]) if ids[i].rsplit("_", 1)[1].isdigit() else ids[i]):
                cid = ids[i]
                rec_num = cid.rsplit("_", 1)[1]
                f.write(json.dumps({
                    "custom_id": cid,
                    "record_number": int(rec_num) if rec_num.isdigit() else rec_num,
                }) + "\n")

    with open(args.out_dir / "subset_confidence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    cl = int(round(args.confidence * 100))
    print(f"Full data: n={n_total}, mean={full_mean:.4f}, std={full_std:.4f}\n")
    header = (f"{'frac':>5} {'n':>6} {'mean':>8} {'±' + str(cl) + '%CI':>9} {'t-CI':>19} {'bootstrap CI':>19} "
              f"{'Δfull':>8} {'rand. dev range':>19}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['fraction'] * 100:>4.0f}% {r['n']:>6} {r['mean']:>8.4f} {r['t_half_width']:>9.4f} "
              f"[{r['t_ci_lo']:.4f}, {r['t_ci_hi']:.4f}] [{r['boot_ci_lo']:.4f}, {r['boot_ci_hi']:.4f}] "
              f"{r['diff_to_full']:>+8.4f} [{r['rand_dev_lo']:+.4f}, {r['rand_dev_hi']:+.4f}]")

    if args.target_margin is not None:
        n_gen = required_n(full_std, args.target_margin, args.confidence)
        n_fpc = required_n(full_std, args.target_margin, args.confidence, population=n_total)
        print(f"\nTarget margin ±{args.target_margin} at {cl}% confidence:")
        print(f"  CI around true score (generalization): n >= {n_gen} ({100 * n_gen / n_total:.1f}% of data)"
              + ("  -> not reachable even with all data" if n_gen > n_total else ""))
        print(f"  Distance from full-data score:          n >= {n_fpc} ({100 * n_fpc / n_total:.1f}% of data)")

    if not args.no_plot:
        plot(rows, full_mean, args.confidence, args.target_margin, args.out_dir / "subset_confidence.png")


if __name__ == "__main__":
    main()
