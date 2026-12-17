#!/usr/bin/env python3
"""
Evidence for why extractively guided decoding WITHOUT the misalignment fix collapses
on SQuAD but not on LegalBench (definition extraction).

Without the fix, the suffix automaton is built over the TOKEN IDS of the tokenized
context (`tokenizer.encode(context)`), so the model can only emit token sequences
that occur verbatim in that tokenization. A string is producible iff it starts and
ends on a token boundary of the tokenized context. With the fix, the automaton is
built over the context's BYTES, so any tokenization of any substring is allowed.

Claims tested (all on the raw outputs in <task>/results, greedy decoding unless noted):

  C1  Reachability: the gold answer is producible without the fix for far fewer
      SQuAD examples than LegalBench examples. Exact, per model tokenizer.
  C2  Unreachable answers explain the SQuAD collapse: the EM difference between EGD
      with and without the fix comes from examples whose gold answer is unreachable.
  C3  Steering: without the fix, word-initial tokens WITHOUT a leading space (the way
      an answer naturally starts) occur in the tokenized context almost only after
      quotes/brackets, so the constraint pushes the model toward quoted spans.
      LegalBench answers (defined terms) are mostly quoted; SQuAD answers are not.
  C4  The LegalBench gains of EGD without the fix (weak models) come from examples
      where it answers with a quoted span while EGD with the fix does not.

Inputs: the greedy and default-decoding outputs of plain decoding and EGD
with/without the fix in experiments/tasks/{squad,legalbench}/results/, as written
by the run.py of each task. The tokenizers are loaded from a local Hugging Face
hub cache (default ~/.cache/huggingface/hub; set EGD_HF_HUB_CACHES to a list of
cache directories separated by os.pathsep to search others instead). The first cached snapshot (in
sorted order) that contains tokenizer.json is used. The cache is filled when the
experiments are run; otherwise download the tokenizers first.

Run with the project environment (needs transformers and the package):
    python misalignment_evidence.py

Outputs (next to this script): misalignment_evidence.csv (all numbers),
table_misalignment.tex (appendix table, LaTeX label tab:misalignment_evidence),
and a report on stdout.
"""
import csv
import json
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from extractivelyguidedgeneration.tokens import vocab_token_to_bytes
from extractivelyguidedgeneration.utils import bytes_to_unicode

HERE = Path(__file__).resolve().parent
TASKS_DIR = HERE.parent.parent
TASKS = {"squad": "context", "legalbench": "text"}  # task -> context field
# Hugging Face hub caches searched for the tokenizers; EGD_HF_HUB_CACHES (os.pathsep-separated) replaces the default
HUB_CACHES = [Path(p) for p in os.environ.get("EGD_HF_HUB_CACHES", str(Path.home() / ".cache/huggingface/hub")).split(os.pathsep)]
# (results dir, display name, Hugging Face id)
MODELS = [
    ("Qwen_Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
    ("meta-llama_Llama-3.2-3B-Instruct", "Llama-3.2-3B", "meta-llama/Llama-3.2-3B-Instruct"),
    ("Qwen_Qwen3.5-9B", "Qwen3.5-9B", "Qwen/Qwen3.5-9B"),
    ("openai_gpt-oss-20b", "GPT-OSS-20B", "openai/gpt-oss-20b"),
    ("allenai_Olmo-3.1-32B-Instruct", "Olmo-3.1-32B-Instruct", "allenai/Olmo-3.1-32B-Instruct"),
    ("meta-llama_Llama-3.3-70B-Instruct", "Llama-3.3-70B", "meta-llama/Llama-3.3-70B-Instruct"),
]
# configurations: (ext_dec, disable_sampling, fix_misalignment)
CONFIGS = {"plain": (False, True, False), "nofix": (True, True, False), "fix": (True, True, True),
           "plain_default": (False, False, False), "nofix_default": (True, False, False),
           "fix_default": (True, False, True)}
OPENERS = "\"'“‘«(["          # characters after which a word starts without a space
N_BOOT, SEED = 1_000_000, 42


# ------------------------------------------------------------------ loading
def snapshot_dir(hf_id):
    name = "models--" + hf_id.replace("/", "--")
    for cache in HUB_CACHES:
        snaps = sorted((cache / name / "snapshots").glob("*/tokenizer.json"))
        if snaps:
            return snaps[0].parent
    raise FileNotFoundError(f"no cached tokenizer for {hf_id}")


def output_path(task, mdir, cfg):
    e, d, f = cfg
    p = (TASKS_DIR / task / "results" / mdir / f"ext_dec_{e}" / f"disable_sampling_{d}" /
         f"fix_misalignment_{f}" / "case_insensitive_False" / "case_fold_False" /
         "speculate_limit_0" / "few_shot_0")
    q = p / "guidance_False" / "output.jsonl"
    return q if q.exists() else p / "output.jsonl"


def load(path):
    out = []
    for line in open(path):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


# ------------------------------------------------------------------ token boundaries
class TokenView:
    """Byte-exact view of a tokenizer, using the package's own token -> bytes mapping."""

    def __init__(self, hf_id):
        self.tok = AutoTokenizer.from_pretrained(snapshot_dir(hf_id))
        u2b = {v: k for k, v in bytes_to_unicode().items()}
        ids = list(range(len(self.tok)))
        self.id_bytes = vocab_token_to_bytes(self.tok, ids, u2b)
        self.mismatches = 0

    def boundaries(self, text):
        """Token ids and the set of byte offsets that are token boundaries."""
        ids = self.tok.encode(text, add_special_tokens=False)
        parts = [self.id_bytes[i] for i in ids]
        if b"".join(parts) != text.encode():
            self.mismatches += 1
        bounds, pos = {0}, 0
        for b in parts:
            pos += len(b)
            bounds.add(pos)
        return ids, parts, bounds


def occurrences(hay: bytes, needle: bytes):
    i = hay.find(needle)
    while i >= 0 and needle:
        yield i
        i = hay.find(needle, i + 1)


def reachable(answers, text, bounds):
    """Gold answer producible without the fix: some occurrence starts and ends on token boundaries."""
    tb = text.encode()
    for a in answers:
        ab = a.encode()
        if any(s in bounds and s + len(ab) in bounds for s in occurrences(tb, ab)):
            return True
    return False


def after_opener(span, text):
    """The (stripped) span occurs in the text directly after a quote/bracket."""
    s = (span or "").strip()
    if not s:
        return False
    i = text.find(s)
    while i >= 0:
        if i > 0 and text[i - 1] in OPENERS:
            return True
        i = text.find(s, i + 1)
    return False


def word_start_profile(text, parts):
    """Counts of word-initial token boundaries by preceding character and whether the
    token has a leading space. Word-initial = token starts an alphanumeric run."""
    counts = {}
    tb, pos = text.encode(), 0
    for b in parts:
        lead_space = b[:1].isspace()
        core = b.lstrip()
        start = pos + (len(b) - len(core))         # byte offset of the first non-space byte
        if core[:1].isalnum() and (start == 0 or not tb[start - 1:start].isalnum()):
            prev = "start" if start == 0 else tb[start - 1:start].decode("latin-1")
            kind = ("opener" if prev in OPENERS or tb[max(0, start - 3):start].decode("utf-8", "ignore") in ("“", "‘", "«")
                    else "space" if prev.isspace() else "start" if prev == "start" else "other")
            counts[(kind, lead_space)] = counts.get((kind, lead_space), 0) + 1
        pos += len(b)
    return counts


# ------------------------------------------------------------------ statistics
def paired(a, b, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap of mean(a - b) in percentage points: (diff, lo, hi, p).
    Resampling examples = multinomial counts of the distinct per-example differences."""
    d = np.round(np.asarray(a, float) - np.asarray(b, float), 9)
    n = len(d)
    vals, cnts = np.unique(d, return_counts=True)
    rng = np.random.default_rng(seed)
    reps = np.concatenate([rng.multinomial(n, cnts / n, size=min(100_000, n_boot - s)) @ vals
                           for s in range(0, n_boot, 100_000)]) / n * 100
    lo, hi = np.percentile(reps, [2.5, 97.5])
    p = min(1.0, 2 * min((reps <= 1e-9).mean(), (reps >= -1e-9).mean()))
    return d.mean() * 100, lo, hi, p


def pct(x):
    return 100.0 * float(np.mean(x)) if len(x) else float("nan")


# ------------------------------------------------------------------ main
def main():
    rows = []           # flat records for the CSV
    per = {}            # (task, model) -> dict of per-example arrays
    profiles = {}       # task -> aggregated word-start profile (all tokenizers)
    for mdir, disp, hf_id in MODELS:
        view = TokenView(hf_id)
        for task, ctxf in TASKS.items():
            outs = {c: load(output_path(task, mdir, cfg)) for c, cfg in CONFIGS.items()}
            ref = outs["plain"]
            for c, recs in outs.items():
                assert len(recs) == len(ref) and all(r[ctxf] == q[ctxf] for r, q in zip(recs, ref)), (task, disp, c)
            reach, gold_q, prof = [], [], profiles.setdefault(task, {})
            for r in ref:
                ids, parts, bounds = view.boundaries(r[ctxf])
                reach.append(reachable(r["answers"], r[ctxf], bounds))
                gold_q.append(after_opener(r["answers"][0], r[ctxf]))
                for k, v in word_start_profile(r[ctxf], parts).items():
                    prof[k] = prof.get(k, 0) + v
            d = {"reach": np.array(reach, bool), "gold_quoted": np.array(gold_q, bool)}
            for c, recs in outs.items():
                d[f"em_{c}"] = np.array([r["is_correct"] for r in recs], float)
                d[f"quoted_{c}"] = np.array([after_opener(r["prediction"], r[ctxf]) for r in recs], float)
                d[f"lead_ws_{c}"] = np.array([bool(r["prediction"]) and r["prediction"][:1].isspace() for r in recs], float)
                d[f"em_strip_{c}"] = np.array([any((r["prediction"] or "").strip() == a for a in r["answers"]) for r in recs], float)
            # C2 sanity: without the fix, an unreachable gold answer can never be matched exactly
            assert not np.any(d["em_nofix"][~d["reach"]]), (task, disp, "no-fix EM on unreachable example")
            per[(task, disp)] = d
        if view.mismatches:
            print(f"[WARN] {disp}: {view.mismatches} contexts whose token bytes do not reassemble to the text")

    report, table = [], {}
    for task in TASKS:
        report.append(f"\n================ {task.upper()} ================")
        # ---- C3 mechanism: where can a word start without a leading space?
        prof = profiles[task]
        tot_nospace = sum(v for (k, ls), v in prof.items() if not ls)
        report.append("C3 word-initial tokens WITHOUT leading space, by preceding character "
                      "(all 6 tokenizers pooled): " + ", ".join(
                          f"{k} {100 * v / tot_nospace:.1f}%" for (k, ls), v in sorted(prof.items(), key=lambda x: -x[1]) if not ls))
        for kind in ("space", "opener"):
            with_ls = prof.get((kind, True), 0)
            without = prof.get((kind, False), 0)
            if with_ls + without:
                report.append(f"   after {kind}: {100 * without / (with_ls + without):.1f}% of word-initial tokens have no leading space")
        for mdir, disp, _ in MODELS:
            d = per[(task, disp)]
            r = d["reach"]
            row = {"task": task, "model": disp, "n": len(r), "reachable_pct": pct(r),
                   "gold_quoted_pct": pct(d["gold_quoted"])}
            for dec in ("", "_default"):
                nf, fx = d[f"em_nofix{dec}"], d[f"em_fix{dec}"]
                diff = paired(nf, fx)
                row.update({
                    f"em_nofix{dec}": pct(nf), f"em_fix{dec}": pct(fx),
                    f"em_diff{dec}": diff[0], f"em_diff{dec}_lo": diff[1], f"em_diff{dec}_hi": diff[2], f"em_diff{dec}_p": diff[3],
                    # C2 decomposition: contribution of each group to the overall difference (pp of all examples)
                    f"contrib_unreachable{dec}": 100 * float(np.sum((nf - fx)[~r])) / len(r),
                    f"contrib_reachable{dec}": 100 * float(np.sum((nf - fx)[r])) / len(r),
                    f"em_nofix_reach{dec}": pct(nf[r]), f"em_fix_reach{dec}": pct(fx[r]),
                    f"em_fix_unreach{dec}": pct(fx[~r]),
                })
            for c in ("plain", "nofix", "fix"):
                row[f"quoted_{c}"] = pct(d[f"quoted_{c}"])
                row[f"lead_ws_{c}"] = pct(d[f"lead_ws_{c}"])
                row[f"em_strip_{c}"] = pct(d[f"em_strip_{c}"])
            q = paired(d["quoted_nofix"], d["quoted_fix"])
            row.update({"quoted_diff": q[0], "quoted_diff_lo": q[1], "quoted_diff_hi": q[2], "quoted_diff_p": q[3]})
            # C4: where do the no-fix vs fix EM changes happen?
            gain = (d["em_nofix"] == 1) & (d["em_fix"] == 0)
            loss = (d["em_nofix"] == 0) & (d["em_fix"] == 1)
            moved = (d["quoted_nofix"] == 1) & (d["quoted_fix"] == 0)
            row.update({"n_gain": int(gain.sum()), "n_loss": int(loss.sum()),
                        "gain_with_move_to_quoted_pct": pct(moved[gain]) if gain.any() else float("nan"),
                        "loss_unreachable_pct": pct(~r[loss]) if loss.any() else float("nan")})
            rows.append(row)
            table[(task, disp)] = row
        # ---- macro average over models (paired bootstrap over examples, same examples for all models)
        ds = [per[(task, disp)] for _, disp, _ in MODELS]
        avg = lambda key: np.mean([d[key] for d in ds], axis=0)
        em_d = paired(avg("em_nofix"), avg("em_fix"))
        q_d = paired(avg("quoted_nofix"), avg("quoted_fix"))
        q_p = paired(avg("quoted_nofix"), avg("quoted_plain"))
        report.append(
            f"C1 reachable without fix (mean over tokenizers): {np.mean([pct(d['reach']) for d in ds]):.1f}% "
            f"(range {min(pct(d['reach']) for d in ds):.1f}-{max(pct(d['reach']) for d in ds):.1f}); "
            f"gold answer directly after quote/bracket: {pct(ds[0]['gold_quoted']):.1f}%")
        report.append(f"   EM no-fix - fix (avg over models, greedy): {em_d[0]:+.2f} pp [{em_d[1]:+.2f}, {em_d[2]:+.2f}], p={em_d[3]:.4g}")
        report.append(f"C3 quoted-span answers (avg): plain {pct(avg('quoted_plain')):.1f}%, no-fix {pct(avg('quoted_nofix')):.1f}%, "
                      f"fix {pct(avg('quoted_fix')):.1f}%; no-fix - fix {q_d[0]:+.2f} pp [{q_d[1]:+.2f}, {q_d[2]:+.2f}] p={q_d[3]:.4g}; "
                      f"no-fix - plain {q_p[0]:+.2f} pp [{q_p[1]:+.2f}, {q_p[2]:+.2f}] p={q_p[3]:.4g}")
        rows.append({"task": task, "model": "AVERAGE", "n": len(ds[0]["reach"]),
                     "reachable_pct": np.mean([pct(d["reach"]) for d in ds]), "gold_quoted_pct": pct(ds[0]["gold_quoted"]),
                     "em_nofix": pct(avg("em_nofix")), "em_fix": pct(avg("em_fix")),
                     "em_diff": em_d[0], "em_diff_lo": em_d[1], "em_diff_hi": em_d[2], "em_diff_p": em_d[3],
                     "quoted_plain": pct(avg("quoted_plain")), "quoted_nofix": pct(avg("quoted_nofix")),
                     "quoted_fix": pct(avg("quoted_fix")), "quoted_diff": q_d[0], "quoted_diff_lo": q_d[1],
                     "quoted_diff_hi": q_d[2], "quoted_diff_p": q_d[3]})
        table[(task, "AVERAGE")] = rows[-1]
        for _, disp, _ in MODELS:
            t = table[(task, disp)]
            report.append(
                f"   {disp:<22} reach {t['reachable_pct']:5.1f}% | EM no-fix {t['em_nofix']:5.1f} fix {t['em_fix']:5.1f} "
                f"(diff {t['em_diff']:+6.2f}; unreachable part {t['contrib_unreachable']:+6.2f}, reachable part {t['contrib_reachable']:+6.2f}) | "
                f"on reachable: no-fix {t['em_nofix_reach']:5.1f} fix {t['em_fix_reach']:5.1f} | "
                f"quoted plain/no-fix/fix {t['quoted_plain']:4.0f}/{t['quoted_nofix']:4.0f}/{t['quoted_fix']:4.0f}% "
                f"(diff {t['quoted_diff']:+5.1f} [{t['quoted_diff_lo']:+.1f},{t['quoted_diff_hi']:+.1f}]) | "
                f"lead-ws no-fix {t['lead_ws_nofix']:4.1f}% | gains {t['n_gain']} ({t['gain_with_move_to_quoted_pct']:.0f}% moved to quoted), "
                f"losses {t['n_loss']} ({t['loss_unreachable_pct']:.0f}% unreachable)")

    print("\n".join(report))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("task", "model", "n"), k))
    with open(HERE / "misalignment_evidence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    write_table(table)
    print(f"\nWrote misalignment_evidence.csv and table_misalignment.tex to {HERE}")


def write_table(t):
    """Appendix table: per model and task, reachability, EM without/with fix, quoted-span rates."""
    def f1(v):
        return f"{v:.1f}"

    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{l rrr rrr rrr}", r"\toprule",
             r" & \multicolumn{3}{c}{SQuAD} & \multicolumn{6}{c}{LegalBench} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-10}",
             r"Model & Reach. & EM\textsubscript{w/o} & EM\textsubscript{w/} & Reach. & EM\textsubscript{w/o} & EM\textsubscript{w/} & Q\textsubscript{plain} & Q\textsubscript{w/o} & Q\textsubscript{w/} \\",
             r"\midrule"]
    for _, disp, _ in MODELS + [(None, "AVERAGE", None)]:
        if disp == "AVERAGE":
            lines.append(r"\midrule")
        s, l = t[("squad", disp)], t[("legalbench", disp)]
        name = "Average" if disp == "AVERAGE" else disp
        lines.append(" & ".join([
            name, f1(s["reachable_pct"]), f1(s["em_nofix"]), f1(s["em_fix"]),
            f1(l["reachable_pct"]), f1(l["em_nofix"]), f1(l["em_fix"]),
            f1(l["quoted_plain"]), f1(l["quoted_nofix"]), f1(l["quoted_fix"])]) + r" \\")
    s, l = t[("squad", "AVERAGE")], t[("legalbench", "AVERAGE")]
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Why extractively guided decoding without the misalignment fix fails on SQuAD but not on "
              r"LegalBench (greedy decoding). Reach.: share of examples whose gold answer can be produced at all "
              r"without the fix, i.e.\ starts and ends on a token boundary of the tokenized context (each model's own "
              r"tokenizer). EM\textsubscript{w/o}, EM\textsubscript{w/}: exact match of our method without and with the fix. "
              r"Q\textsubscript{plain}, Q\textsubscript{w/o}, Q\textsubscript{w/}: share (\%) of the models' \emph{predicted} "
              r"answers that occur in the document directly after an opening quotation mark or bracket, for "
              r"unconstrained decoding and for our method without and with the fix. For comparison, this holds for "
              rf"{l['gold_quoted_pct']:.1f}\% of the gold answers on LegalBench and {s['gold_quoted_pct']:.1f}\% on SQuAD.}}",
              r"\label{tab:misalignment_evidence}", r"\end{table*}", ""]
    (HERE / "table_misalignment.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
