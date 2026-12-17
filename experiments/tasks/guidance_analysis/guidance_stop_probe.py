#!/usr/bin/env python3
"""Why does guidance stop? Re-runs the guidance baseline and records its last decision.

guidance (v0.3.1, models/_engine/_engine.py, ~l. 500-533) does not mask the vocabulary
when the grammar is in an accepting state: it takes the model's unconstrained choice
and, if that token is not allowed, emits EOS instead. Every guidance output therefore
ends in one of these ways:

  genuine    the model chose EOS itself
  forced     the model chose a disallowed token, which guidance replaced by EOS
  complete   the grammar could not be extended any further (no EOS step)
  limit      the token limit was reached

This script re-runs guidance exactly as the experiments do (same prompts, grammars,
model loading and code path, incl. the GPT-OSS analysis channel) on a random sample,
and records the engine's own decisions, so there is no re-tokenization. Two read-only
hooks are installed in this process only (the installed package is not modified and
its behaviour is unchanged):

  * Engine.get_next_token_with_top_k is wrapped to keep the token the model chose and
    its distribution; guidance later overwrites the token id with EOS in place when it
    substitutes, which identifies forced stops exactly.
  * Engine.__call__ is re-compiled from its source with one added line that keeps the
    grammar mask in accepting states. From the mask we get what standard constrained
    decoding (mask + renormalise, greedy) would have chosen at the stop point.

EOS probability mass, at every accepting step (the output may end there):
  p_eos_model     P(EOS) under the model
  p_eos_guidance  P(EOS) + P(disallowed tokens): guidance's effective EOS probability,
                  since every disallowed choice becomes EOS
  p_eos_masked    P(EOS) / P(allowed tokens): standard constrained decoding
Reported at the stop step and pooled over all accepting steps (also those where
generation continued, so the shift is measured independently of greedy decisions).

Per example: stop type, P(EOS), the model's token and the best allowed token, whether
masked greedy decoding would have continued, and whether the re-run reproduces the
stored output (`reproduced`; differences come from other GPUs/kernels or, for
Qwen3.5-9B, the cache issue described in squad/analyze/README.md).

    python guidance_stop_probe.py --task universalner --model Qwen/Qwen2.5-0.5B-Instruct --sample 200
    ./run_probes.sh     # the paper setting
writes probe_<task>_<model>.jsonl (per example) and probe_<task>_<model>.summary.json.
"""
import argparse
import inspect
import json
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import guidance
from guidance import lark
from guidance.models import Transformers
from guidance.models._engine import _engine as engine_module

TASKS_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
MAX_NEW_TOKENS = 4096  # run.py default

# ------------------------------------------------------------------ read-only hooks
CALLS = []  # one entry per sampling step of the current generation
_orig_next = engine_module.Engine.get_next_token_with_top_k


def _eos_masses(p, mask, eos):
    """EOS probability under the model, guidance's effective rule and masked decoding."""
    m = np.frombuffer(mask, dtype=np.uint8) != 0
    m = m[:len(p)] if len(m) >= len(p) else np.pad(m, (0, len(p) - len(m)))
    p_allowed = float(p[m].sum())  # includes EOS (allowed in accepting states)
    p_eos = float(p[eos])
    return m, {"p_eos_model": p_eos,
               "p_eos_guidance": p_eos + (1.0 - p_allowed),  # disallowed choices become EOS
               "p_eos_masked": p_eos / p_allowed if p_allowed > 0 else float("nan"),  # mask + renormalise
               "p_allowed": p_allowed}


def _next_token_hook(self, logits, logits_lat_ms, token_ids, mask, temperature, k, compute_unmasked_probs,
                     sampling_params):
    out = _orig_next(self, logits=logits, logits_lat_ms=logits_lat_ms, token_ids=token_ids, mask=mask,
                     temperature=temperature, k=k, compute_unmasked_probs=compute_unmasked_probs,
                     sampling_params=sampling_params)
    lg = np.asarray(logits, dtype=np.float64)
    p = np.exp(lg - lg.max())
    p /= p.sum()
    eos = self.tokenizer.eos_token_id
    accepting = mask is None
    real_mask = getattr(self, "_probe_mask", None) if accepting else mask
    self._probe_mask = None
    step = {"eos": eos, "accepting": accepting, "chosen": int(out.token_id), "obj": out}
    if accepting and real_mask is not None:
        m, masses = _eos_masses(p, real_mask, eos)
        step.update(masses)
        masked = np.where(m, p, -1.0)
        step["masked_choice"] = int(masked.argmax())
    step["p_chosen"] = float(p[step["chosen"]])
    step["p_eos"] = float(p[eos])
    CALLS.append(step)  # scalars only: the distributions are not kept
    return out


def _install_hooks():
    src = textwrap.dedent(inspect.getsource(engine_module.Engine.__call__))
    old = "                mask_for_sampling = None\n"
    assert src.count(old.lstrip(" ").rstrip("\n")) == 1, "guidance source differs from v0.3.1"
    indent = old[:len(old) - len(old.lstrip(" "))]
    # dedent removed 4 spaces of class indentation
    indent = indent[4:]
    src = src.replace(indent + "mask_for_sampling = None\n",
                      indent + "mask_for_sampling = None\n" + indent + "self._probe_mask = mask\n", 1)
    assert "self._probe_mask = mask" in src
    ns = {}
    exec(compile(src, engine_module.__file__, "exec"), engine_module.__dict__, ns)
    engine_module.Engine.__call__ = ns["__call__"]
    engine_module.Engine.get_next_token_with_top_k = _next_token_hook


# ------------------------------------------------------------------ experiment code path
def guidance_output_path(task, model):
    return (TASKS_DIR / task / "results" / model.replace("/", "_") / "ext_dec_False"
            / "disable_sampling_False" / "fix_misalignment_False" / "case_insensitive_False"
            / "case_fold_False" / "speculate_limit_0" / "few_shot_0" / "guidance_True" / "output.jsonl")


def grammar_for(task, context):
    """Verbatim from extractivelyguidedgeneration/experiments/<task>/<task>.py."""
    text_json = json.dumps(context)
    if task == "universalner":
        return f"""
start: [record ("\\n" record)* "\\n"?]
record: entity_type "," substring
entity_type: "PER" | "ORG" | "LOC"
substring: %regex {{ "substring_chars": {text_json} }}
"""
    return f"""
        start: %regex {{ "substring_chars": {text_json} }}
        """


def run_guidance(lm, model_name, prompt, grammar):
    """Verbatim control flow of the experiments' guidance branch."""
    if "gpt-oss" in model_name.lower():
        thinking_grammar = """
        start: TEXT <|end|>
        TEXT: /(.|\\n)+/
        """
        lm_current = lm + prompt + "<|channel|>analysis<|message|>"
        lm_current += lark(thinking_grammar, name="thinking", max_tokens=MAX_NEW_TOKENS)
        thinking_tokens_cnt = lm_current._get_usage().output_tokens
        lm_current += "<|start|>assistant<|channel|>final<|message|>"
        CALLS.clear()  # only the final answer is analysed
        budget = max(1, MAX_NEW_TOKENS - thinking_tokens_cnt - 8)
        lm_current += lark(grammar, name="extracted_substring", max_tokens=budget)
    else:
        budget = MAX_NEW_TOKENS
        lm_current = lm + prompt + lark(grammar, name="extracted_substring", max_tokens=budget)
    return lm_current["extracted_substring"] or "", budget


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["squad", "legalbench", "universalner"])
    ap.add_argument("--model", required=True, help="HF model id, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--sample", type=int, default=200, help="random sample size (same indices for all models)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    _install_hooks()
    recs = [json.loads(l) for l in open(guidance_output_path(args.task, args.model)) if l.strip()]
    idxs = sorted(random.Random(args.seed).sample(range(len(recs)), min(args.sample, len(recs))))
    ctx_key = "context" if args.task == "squad" else "text"

    kwargs = {"dtype": torch.bfloat16, "device_map": "auto", "low_cpu_mem_usage": True, "trust_remote_code": True}
    try:  # same attention implementation as the experiments
        from extractivelyguidedgeneration.utils import select_flash_attention
        kwargs["attn_implementation"] = select_flash_attention(args.model)
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] select_flash_attention unavailable ({e}); using the default attention", file=sys.stderr)
    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    except ImportError as e:  # e.g. flash-attn not installed (CPU test)
        print(f"[WARN] {e}; loading with the default attention", file=sys.stderr)
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    lm = Transformers(model, tokenizer=tok, echo=False)

    name = args.model.split("/")[-1]
    rows = []
    with open(OUT_DIR / f"probe_{args.task}_{name}.jsonl", "w") as fh:
        for done, k in enumerate(idxs):
            r = recs[k]
            CALLS.clear()
            pred, budget = run_guidance(lm, args.model, r["prompt"], grammar_for(args.task, r[ctx_key]))
            row = {"idx": k, "prediction": pred, "stored": r["prediction"] or "",
                   "reproduced": pred == (r["prediction"] or ""), "steps": len(CALLS)}
            last = CALLS[-1] if CALLS else None
            eos = last["eos"] if last else None
            if last is None:
                row["stop_type"] = "complete"
            else:
                substituted = last["chosen"] != eos and int(last["obj"].token_id) == eos
                if substituted:
                    row["stop_type"] = "forced"
                elif last["chosen"] == eos:
                    row["stop_type"] = "genuine"
                elif len(CALLS) >= budget:
                    row["stop_type"] = "limit"
                else:
                    row["stop_type"] = "complete"
                row["p_eos"] = last["p_eos"]
                row["model_token"] = tok.decode([last["chosen"]])
                row["p_model_token"] = last["p_chosen"]
                if "masked_choice" in last:
                    row["masked_choice"] = tok.decode([last["masked_choice"]])
                    row["would_continue"] = last["masked_choice"] != eos
                    for key in ("p_eos_model", "p_eos_guidance", "p_eos_masked", "p_allowed"):
                        row[f"stop_{key}"] = last[key]
            # all accepting steps of this output (incl. those where generation went on)
            acc = [c for c in CALLS if "p_eos_model" in c]
            row["accepting_steps"] = len(acc)
            for key in ("p_eos_model", "p_eos_guidance", "p_eos_masked"):
                row[f"mean_{key}"] = float(np.mean([c[key] for c in acc])) if acc else None
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (done + 1) % 50 == 0:
                print(f"{done + 1}/{len(idxs)}", flush=True)

    n = len(rows)
    share = lambda f: round(100 * sum(map(f, rows)) / n, 2)
    summary = {"task": args.task, "model": args.model, "n": n, "guidance": guidance.__version__,
               **{f"{s}_pct": share(lambda x, s=s: x["stop_type"] == s)
                  for s in ("genuine", "forced", "complete", "limit")},
               # only stops that went through the EOS step (genuine/forced) have a stop decision
               "would_continue_pct": share(lambda x: x["stop_type"] in ("genuine", "forced")
                                           and x.get("would_continue", False)),
               "reproduced_pct": share(lambda x: x["reproduced"]),
               "median_p_eos_forced": float(np.median([x["p_eos"] for x in rows if x["stop_type"] == "forced"]
                                                      or [float("nan")]))}
    # EOS mass: at the stop step, and pooled over every accepting step of every output
    for key in ("p_eos_model", "p_eos_guidance", "p_eos_masked"):
        stop_vals = [x[f"stop_{key}"] for x in rows
                     if f"stop_{key}" in x and x["stop_type"] in ("genuine", "forced")]
        summary[f"stop_mean_{key}"] = float(np.mean(stop_vals)) if stop_vals else None
        w = [(x[f"mean_{key}"], x["accepting_steps"]) for x in rows if x["accepting_steps"]]
        summary[f"steps_mean_{key}"] = float(sum(v * c for v, c in w) / sum(c for _, c in w)) if w else None
    summary["accepting_steps"] = int(sum(x["accepting_steps"] for x in rows))
    (OUT_DIR / f"probe_{args.task}_{name}.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
