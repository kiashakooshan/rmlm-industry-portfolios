"""freq_calibration.py - is a bootstrap selection frequency a usable probability? (simulation, truth known)
For edges binned by their frequency (0.1-0.3, ..., 0.9-1.0) report the share that are true edges, for the raw model-true setting, and for the additive-factor setting
(c=2) without and with market-proxy removal (factor-adjusted RMLM-Bag). Usage (from python/): python freq_calibration.py --reps 6 --B 30   Outputs -> ../results/freq_calibration/
"""
import argparse, os
import numpy as np, pandas as pd
from rmlm.fast_lib import *
from method_sweep import freq_matrix, mk_pipe
from factor_robust import resid_losses
from extra_experiments import sim_hidden_add

def main():
    p = argparse.ArgumentParser(); p.add_argument("--reps", type=int, default=6); p.add_argument("--B", type=int, default=30); p.add_argument("--out", default="../results/freq_calibration"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    d, n = 30, 2285; bins = [0.1, 0.3, 0.5, 0.7, 0.9, 1.01]; rec = []
    for lab, c, adj in (("model true", 0, False), ("factor c=2, raw", 2.0, False), ("factor c=2, adjusted", 2.0, True)):
        for rep in range(a.reps):
            X, A, _ = simulate_rmlm(d, n, 0.1, seed=1100 + rep) if c == 0 else sim_hidden_add(d, n, 0.1, c, 1100 + rep); truth = hard_threshold_dag(A, 0.0); Xv = resid_losses(X) if adj else X
            M = freq_matrix(Xv, a.B, np.random.default_rng(rep), mk_pipe(.11, .04, .1))
            for j in range(d):
                for i in range(d):
                    if j != i and M[j, i] >= bins[0]: rec.append(dict(setting=lab, freq=M[j, i], true=int((j, i) in truth), rep=rep))
    T = pd.DataFrame(rec); T["bin"] = pd.cut(T.freq, bins, right=False, labels=["0.1-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", "0.9-1.0"])
    G = T.groupby(["setting", "bin"], observed=True).agg(edges=("true", "size"), share_true=("true", "mean")).round(3); G.to_csv(f"{a.out}/calibration.csv"); print(G.to_string())
    open(f"{a.out}/summary.txt", "w").write(f"reps={a.reps}, B={a.B}; share of true edges among edges in each frequency bin (pooled over reps)\n" + G.to_string())
if __name__ == "__main__":
    main()
