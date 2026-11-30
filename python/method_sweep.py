"""method_sweep.py - look for better components of the pipeline, judged by edge-ranking quality (average precision, AP) against the known truth.
All variants are scored by block-bootstrap selection frequency (B resamples), so they are comparable with RMLM-Bag (base).
Variants: base (k1=0.11n, k2=0.04n, delta=0.1) | k2 grid (0.03,0.04,0.05 n averaged) | k1 = 0.06n / 0.16n | delta = 0.05 / 0.15 |
          tc-order (causal-tail-coefficient order, Algorithm 2 with that order) | hybrid (average of base and tc-order scores) | tc+cons hybrid is not tested.
Settings: model true (density 0.1) and additive factor c=2 (density 0.1).   Usage (from python/): python method_sweep.py --reps 4 --B 30       Outputs -> ../results/method_sweep/
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from rmlm.fast_lib import *
from consensus_order import mbb, nrm
from extra_experiments import sim_hidden_add
from baseline_order import tail_coef_scores

def ap_of(M, truth, d):
    T = np.zeros((d, d))
    for (j, i) in truth: T[j, i] = 1
    off = ~np.eye(d, dtype=bool); iu = np.triu_indices(d, 1); return average_precision_score(T[off], M[off]), average_precision_score(np.maximum(T, T.T)[iu], np.maximum(M, M.T)[iu])
def freq_matrix(X, B, rng, edge_fn):
    d = X.shape[1]; M = np.zeros((d, d))
    for _ in range(B):
        for (j, i) in edge_fn(mbb(X, 20, rng)): M[j, i] += 1
    return M / B
def mk_pipe(k1, k2, delta): return lambda Xb: pipeline(Xb, 1.3, 0.1, int(k1 * len(Xb)), int(k2 * len(Xb)), delta)[0]
def tc_edges(Xb, k2=.04, delta=.1):
    sc = tail_coef_scores(Xb); groups = [[int(v)] for v in np.argsort(-sc)]; return hard_threshold_dag(nrm(algorithm2(to_frechet(Xb), groups, int(k2 * len(Xb)))), delta)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--reps", type=int, default=4); p.add_argument("--B", type=int, default=30); p.add_argument("--out", default="../results/method_sweep"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    d, n = 30, 2285; rows = []
    for lab, c in (("model true", 0), ("additive factor c=2", 2.0)):
        for rep in range(a.reps):
            seed = 900 + rep
            X, A, _ = simulate_rmlm(d, n, 0.1, seed=seed) if c == 0 else sim_hidden_add(d, n, 0.1, c, seed); truth = hard_threshold_dag(A, 0.0); rng = np.random.default_rng(rep)
            V = {"base": freq_matrix(X, a.B, rng, mk_pipe(.11, .04, .1))}
            Vk = [freq_matrix(X, a.B, rng, mk_pipe(.11, k2, .1)) for k2 in (.03, .05)]; V["k2 grid (.03,.04,.05)"] = (V["base"] + Vk[0] + Vk[1]) / 3
            V["k1=0.06n"] = freq_matrix(X, a.B, rng, mk_pipe(.06, .04, .1)); V["k1=0.16n"] = freq_matrix(X, a.B, rng, mk_pipe(.16, .04, .1))
            V["delta=0.05"] = freq_matrix(X, a.B, rng, mk_pipe(.11, .04, .05)); V["delta=0.15"] = freq_matrix(X, a.B, rng, mk_pipe(.11, .04, .15))
            V["tc-order"] = freq_matrix(X, a.B, rng, tc_edges); V["hybrid base+tc"] = (V["base"] + V["tc-order"]) / 2
            ts = [tail_coef_scores(mbb(X, 20, rng)) for _ in range(a.B)]
            for k, M in V.items():
                ap, apk = ap_of(M, truth, d); rows.append(dict(setting=lab, rep=rep, variant=k, AP_directed=ap, AP_skeleton=apk))
            print(lab, rep, {r["variant"]: round(r["AP_directed"], 2) for r in rows[-len(V):]}, flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{a.out}/method_sweep.csv", index=False); G = T.groupby(["setting", "variant"]).mean(numeric_only=True).drop(columns="rep").round(3)
    G.to_csv(f"{a.out}/summary.csv"); print(G.to_string()); open(f"{a.out}/summary.txt", "w").write(f"reps={a.reps}, B={a.B}, d=30, n=2285, density 0.1\n" + G.to_string())
if __name__ == "__main__":
    main()
