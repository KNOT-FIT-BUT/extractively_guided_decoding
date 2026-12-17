"""Agreement between the two FactsGrounding judges (per-judge 'solo' grounding of make_tables.py)."""
import sys, numpy as np
sys.argv = ["make_tables.py"]
import make_tables as mt
from scipy.stats import pearsonr, kendalltau
scores, n = mt.score_runs()
J = [j for j, _ in mt.JUDGES]; print("judges", J, "records", n)
a_all, b_all = [], []
run_a, run_b, runs = [], [], []
for key, m in scores.items():
    (va, aa), (vb, ab) = m[f"grounding_{J[0]}"], m[f"grounding_{J[1]}"]
    both = (aa > 0) & (ab > 0)
    a_all.append(va[both]); b_all.append(vb[both])
    run_a.append(100 * va[aa > 0].mean()); run_b.append(100 * vb[ab > 0].mean()); runs.append(key)
a = np.concatenate(a_all); b = np.concatenate(b_all)
po = (a == b).mean(); pa, pb = a.mean(), b.mean(); pe = pa * pb + (1 - pa) * (1 - pb)
print(f"responses judged by both: {len(a)}; agreement {100*po:.1f}%; Cohen kappa {(po-pe)/(1-pe):.3f}; grounded share {100*pa:.1f} vs {100*pb:.1f}")
r = pearsonr(run_a, run_b); print(f"per-run (model x config, n={len(runs)}) Pearson r = {r[0]:.3f}")
# per configuration averaged over models
cfg = sorted({s for _, s in runs}, key=lambda s: mt.CONFIG_NUMBER[s])
ca = [np.mean([x for x, (m, s) in zip(run_a, runs) if s == c]) for c in cfg]
cb = [np.mean([x for x, (m, s) in zip(run_b, runs) if s == c]) for c in cfg]
for c, x, y in zip(cfg, ca, cb): print(f"  config {mt.CONFIG_NUMBER[c]:2d}: {x:5.1f} {y:5.1f}")
print(f"config ranking Kendall tau = {kendalltau(ca, cb)[0]:.3f}")
