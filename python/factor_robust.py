"""factor_robust.py - can a pre-processing step restore edge-ranking quality when a common factor violates the model? (simulation, truth known)
Data: RMLM + additive common factor of strength c (c=0: model true). The analyst only sees the cross-sectional mean m_t of the nodes (a market proxy).
Variants (all scored by block-bootstrap frequency, AP against the true minimum DAG):
  raw         : RMLM-Bag on the data as they are
  resid       : regress each node on m_t (OLS), keep max(residual,0)     (analogue of the market-removed losses used on real data)
  drop5       : drop the 5% of days with the largest m_t (market-wide crash days), then RMLM-Bag
  resid+drop5 : both
Usage (from python/): python factor_robust.py --reps 4 --B 30      Outputs -> ../results/factor_robust/
"""
import argparse, os
import numpy as np, pandas as pd
from rmlm.fast_lib import *
from method_sweep import freq_matrix, mk_pipe, ap_of
from extra_experiments import sim_hidden_add

def resid_losses(X):
    m = X.mean(axis=1); return np.maximum(np.column_stack([X[:, j] - np.polyfit(m, X[:, j], 1)[0] * m for j in range(X.shape[1])]), 0)
def drop_top(X, q=0.05):
    m = X.mean(axis=1); return X[m <= np.quantile(m, 1 - q)]

def main():
    p = argparse.ArgumentParser(); p.add_argument("--reps", type=int, default=4); p.add_argument("--B", type=int, default=30); p.add_argument("--out", default="../results/factor_robust"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    d, n = 30, 2285; rows = []
    for c in (0, 1.0, 2.0, 4.0):
        for rep in range(a.reps):
            X, A, _ = simulate_rmlm(d, n, 0.1, seed=950 + rep) if c == 0 else sim_hidden_add(d, n, 0.1, c, 950 + rep); truth = hard_threshold_dag(A, 0.0); rng = np.random.default_rng(rep)
            for lab, Xv in (("raw", X), ("resid", resid_losses(X)), ("drop5", drop_top(X)), ("resid+drop5", drop_top(resid_losses(X)))):
                M = freq_matrix(Xv, a.B, rng, mk_pipe(.11, .04, .1)); ap, apk = ap_of(M, truth, d); rows.append(dict(c=c, rep=rep, variant=lab, AP_directed=ap, AP_skeleton=apk))
            print(c, rep, {r["variant"]: round(r["AP_directed"], 2) for r in rows[-4:]}, flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{a.out}/factor_robust.csv", index=False); G = T.groupby(["c", "variant"]).mean(numeric_only=True).drop(columns="rep").round(3); G.to_csv(f"{a.out}/summary.csv"); print(G.to_string())
    open(f"{a.out}/summary.txt", "w").write(f"reps={a.reps}, B={a.B}, d=30, n=2285, density 0.1\n" + G.to_string())
if __name__ == "__main__":
    main()
