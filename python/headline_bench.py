"""headline_bench.py - headline simulation table with many replications (mean +- s.e.).
Methods (edge score -> average precision vs true minimum DAG): single run (0/1), RMLM-Bag (block-bootstrap selection frequency), FA-RMLM-Bag (same after removing the equal-weighted market factor).
Settings: model true, additive common factor c=2, additive factor c=4 (density 0.1, d=30, n=2285). Paired by replication, so differences also get a paired s.e. and win rate.
Usage (from python/): python headline_bench.py --reps 20 --B 30 --part 0 --nparts 1     Outputs -> ../results/headline/
"""
import argparse, os, time
import numpy as np, pandas as pd
from rmlm.fast_lib import *
from method_sweep import freq_matrix, mk_pipe, ap_of
from factor_robust import resid_losses
from extra_experiments import sim_hidden_add

def main():
    p = argparse.ArgumentParser(); p.add_argument("--reps", type=int, default=20); p.add_argument("--B", type=int, default=30); p.add_argument("--cs", default="0,2,4"); p.add_argument("--out", default="../results/headline"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    d, n = 30, 2285; rows = []; f = f"{a.out}/headline_raw.csv"
    if os.path.exists(f): rows = pd.read_csv(f).to_dict("records")
    done = {(r["c"], r["rep"]) for r in rows}
    for c in [float(x) for x in a.cs.split(",")]:
        for rep in range(a.reps):
            if (c, rep) in done: continue
            t0 = time.time(); seed = 3000 + rep; X, A, _ = simulate_rmlm(d, n, 0.1, seed=seed) if c == 0 else sim_hidden_add(d, n, 0.1, c, seed); truth = hard_threshold_dag(A, 0.0); rng = np.random.default_rng(rep)
            ks, kA = int(.11 * n), int(.04 * n); e0, _, _ = pipeline(X, 1.3, 0.1, ks, kA, 0.1); S = np.zeros((d, d))
            for (j, i) in e0: S[j, i] = 1
            out = {"single": ap_of(S, truth, d)}
            out["bag"] = ap_of(freq_matrix(X, a.B, rng, mk_pipe(.11, .04, .1)), truth, d); out["fa_bag"] = ap_of(freq_matrix(resid_losses(X), a.B, rng, mk_pipe(.11, .04, .1)), truth, d)
            for k, (ap, apk) in out.items(): rows.append(dict(c=c, rep=rep, method=k, AP_directed=ap, AP_skeleton=apk))
            pd.DataFrame(rows).to_csv(f, index=False); print(c, rep, {k: round(v[0], 3) for k, v in out.items()}, round(time.time() - t0), "s", flush=True)
    T = pd.DataFrame(rows); W = T.pivot_table(index=["c", "rep"], columns="method", values="AP_directed").reset_index(); lines = []
    for c, g in W.groupby("c"):
        for m in ("single", "bag", "fa_bag"): lines.append(f"c={c:g} {m:7s} AP={g[m].mean():.3f} +- {g[m].std(ddof=1)/np.sqrt(len(g)):.3f}")
        for a_, b_ in (("bag", "single"), ("fa_bag", "bag")):
            dlt = g[a_] - g[b_]; lines.append(f"c={c:g}   {a_}-{b_}: {dlt.mean():+.3f} +- {dlt.std(ddof=1)/np.sqrt(len(g)):.3f}  win {np.mean(dlt > 0):.0%}  (n={len(g)})")
    open(f"{a.out}/summary.txt", "w").write(f"B={a.B}, d=30, n=2285, density 0.1; mean AP (directed) +- s.e.\n" + "\n".join(lines)); print("\n".join(lines))
if __name__ == "__main__":
    main()
