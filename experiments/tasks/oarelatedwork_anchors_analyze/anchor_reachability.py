#!/usr/bin/env python3
"""OARelatedWork-anchors: can the anchor be echoed WITHOUT the misalignment fix?

Counterpart of legalbench/analyze/misalignment_evidence.py (reachability of the gold answer on
SQuAD / LegalBench). Without the fix, the suffix automaton is built over
`tokenizer.encode(text, add_special_tokens=False)` (oarelatedwork_anchors.py), so the output must
be a contiguous token sequence of that tokenization: it starts and ends on a token boundary of
the tokenized Text. With the fix, any substring is allowed. Token boundaries are computed
byte-exactly with the package's own token -> bytes mapping (as misalignment_evidence.py), per
model tokenizer (cached Hugging Face tokenizers).

Per subset and model tokenizer (over the 1,200 examples):
  echo_reachable_pct   the Anchor itself starts and ends on token boundaries (exact echo possible)
  ao_reachable_pct     an anchor-only answer is possible: the shortest token-aligned span that
                       contains the Anchor adds no word on either side (make_tables.side_words;
                       only examples where the Text has words next to the Anchor, as AO)
  hit_reachable_pct    a Hit is possible: that span adds at most WINDOW (10) words per side
Behaviour (greedy decoding, ours without the fix = 8, with the fix = 9, plain = 2), split by
ao_reachable (per model, then averaged over models in the AVERAGE rows):
  ao_<cfg>_reach / ao_<cfg>_unreach   anchor-only predictions, % of the examples of the group
  hit_<cfg>_reach / hit_<cfg>_unreach Hit, % of the examples of the group
Sanity check (asserted): without the fix there is no anchor-only prediction where it is not
reachable, and no prediction that does not start and end on token boundaries.

Run with the project environment (needs transformers and the package):
    python anchor_reachability.py
Writes anchor_reachability.csv; report on stdout (saved as anchor_reachability.log).
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # repository root (extractivelyguidedgeneration)
from transformers import AutoTokenizer  # noqa: E402

import make_tables as mt  # noqa: E402
from extractivelyguidedgeneration.tokens import vocab_token_to_bytes  # noqa: E402
from extractivelyguidedgeneration.utils import bytes_to_unicode  # noqa: E402

# Hugging Face hub caches searched for the tokenizers; more can be given in EGD_HF_HUB_CACHES (os.pathsep-separated)
HUB_CACHES = [Path(p) for p in os.environ.get("EGD_HF_HUB_CACHES", str(Path.home() / ".cache/huggingface/hub")).split(os.pathsep)]
HF_ID = {  # results dir -> Hugging Face id (as misalignment_evidence.py)
    "Qwen_Qwen2.5-0.5B-Instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "meta-llama_Llama-3.2-3B-Instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen_Qwen3.5-9B": "Qwen/Qwen3.5-9B",
    "openai_gpt-oss-20b": "openai/gpt-oss-20b",
    "allenai_Olmo-3.1-32B-Instruct": "allenai/Olmo-3.1-32B-Instruct",
    "meta-llama_Llama-3.3-70B-Instruct": "meta-llama/Llama-3.3-70B-Instruct",
}
CFG = {mt.CONFIG_NUMBER[s]: s for s in mt.SELECTED}
BEHAVIOUR = [2, 8, 9]


def snapshot_dir(hf_id):
    name = "models--" + hf_id.replace("/", "--")
    for cache in HUB_CACHES:
        snaps = sorted((cache / name / "snapshots").glob("*/tokenizer.json"))
        if snaps:
            return snaps[0].parent
    raise FileNotFoundError(f"no cached tokenizer for {hf_id}")


class TokenView:
    """Byte-exact token boundaries (as misalignment_evidence.py)."""

    def __init__(self, hf_id):
        self.tok = AutoTokenizer.from_pretrained(snapshot_dir(hf_id))
        u2b = {v: k for k, v in bytes_to_unicode().items()}
        self.id_bytes = vocab_token_to_bytes(self.tok, list(range(len(self.tok))), u2b)
        self.mismatches = 0

    def boundaries(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        parts = [self.id_bytes[i] for i in ids]
        if b"".join(parts) != text.encode():
            self.mismatches += 1
        bounds, pos = [0], 0
        for b in parts:
            pos += len(b)
            bounds.append(pos)
        return bounds


def aligned(pred, text_b, bset):
    """The prediction occurs in the text starting and ending on token boundaries."""
    pb = pred.encode()
    i = text_b.find(pb)
    while i >= 0 and pb:
        if i in bset and i + len(pb) in bset:
            return True
        i = text_b.find(pb, i + 1)
    return False


def main():
    data = mt.load_runs()
    rows = []
    for mdir, display, _ in mt.MODELS:
        view = TokenView(HF_ID[mdir])
        for skey, d in data.items():
            echo, ao_r, hit_r, eligible = [], [], [], []
            bset_of = {}
            for i in d["ids"]:
                text, anchor = d["examples"][i]
                tb, ab = text.encode(), anchor.encode()
                bounds = view.boundaries(text)
                bset_of[i] = set(bounds)
                a0 = tb.find(ab)
                assert a0 >= 0 and tb.find(ab, a0 + 1) < 0, "anchor must occur exactly once"
                a1 = a0 + len(ab)
                echo.append(a0 in bset_of[i] and a1 in bset_of[i])
                s = max(b for b in bounds if b <= a0)
                e = min(b for b in bounds if b >= a1)
                try:
                    span = tb[s:e].decode()
                except UnicodeDecodeError:  # boundary inside a multi-byte character
                    span = None
                al, ar = mt.side_words(text, anchor)
                eligible.append(al > 0 or ar > 0)
                lr = mt.side_words(span, anchor) if span is not None else (np.inf, np.inf)
                ao_r.append(span is not None and lr == (0, 0))
                hit_r.append(span is not None and max(lr) <= mt.WINDOW)
            echo, ao_r, hit_r, eligible = map(np.array, (echo, ao_r, hit_r, eligible))
            row = {"subset": skey, "model": display, "n": len(echo),
                   "echo_reachable_pct": 100 * echo.mean(),
                   "ao_reachable_pct": 100 * ao_r[eligible].mean(),
                   "hit_reachable_pct": 100 * hit_r.mean(),
                   "n_ao_reachable": int((ao_r & eligible).sum()), "n_ao_unreachable": int((~ao_r & eligible).sum())}
            for c in BEHAVIOUR:
                recs = d["runs"][(mdir, CFG[c])]
                ao, hit, misaligned = [], [], 0
                for i in d["ids"]:
                    text, anchor = d["examples"][i]
                    p = recs[i]["prediction"] or ""
                    h = mt.safe_in(p, text) and mt.safe_in(anchor, p)
                    lr = mt.side_words(p, anchor) if h else (np.inf, np.inf)
                    hw = h and max(lr) <= mt.WINDOW
                    al, ar = mt.side_words(text, anchor)
                    hit.append(hw)
                    ao.append(hw and lr == (0, 0) and (al > 0 or ar > 0))
                    if c == 8 and p and mt.safe_in(p, text) and not aligned(p, text.encode(), bset_of[i]):
                        misaligned += 1
                ao, hit = np.array(ao), np.array(hit)
                for grp, mask in (("reach", ao_r & eligible), ("unreach", ~ao_r & eligible)):
                    row[f"ao_{c}_{grp}"] = 100 * ao[mask].mean() if mask.any() else float("nan")
                    row[f"hit_{c}_{grp}"] = 100 * hit[mask].mean() if mask.any() else float("nan")
                if c == 8:
                    row["nofix_misaligned_predictions"] = misaligned
                    assert not (ao & ~ao_r).any(), f"{skey} {display}: anchor-only without the fix where unreachable"
            rows.append(row)
        print(f"{display}: tokenizer round-trip mismatches {view.mismatches}", file=sys.stderr)

    keys = [k for k in rows[0] if k not in ("subset", "model")]
    for skey in data:
        sub = [r for r in rows if r["subset"] == skey]
        avg = {"subset": skey, "model": "AVERAGE"}
        for k in keys:
            avg[k] = float(np.nanmean([r[k] for r in sub]))
        rows.append(avg)
    with open(HERE / "anchor_reachability.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

    for r in rows:
        print(f"{r['subset']:9s} {r['model']:22s} echo reachable {r['echo_reachable_pct']:5.1f}%  "
              f"anchor-only reachable {r['ao_reachable_pct']:5.1f}%  Hit reachable {r['hit_reachable_pct']:5.1f}%  "
              f"| AO% reach/unreach: plain {r['ao_2_reach']:5.1f}/{r['ao_2_unreach']:5.1f}  "
              f"no fix {r['ao_8_reach']:5.1f}/{r['ao_8_unreach']:5.1f}  fix {r['ao_9_reach']:5.1f}/{r['ao_9_unreach']:5.1f}  "
              f"| misaligned no-fix preds {r['nofix_misaligned_predictions']:.0f}")


if __name__ == "__main__":
    main()
