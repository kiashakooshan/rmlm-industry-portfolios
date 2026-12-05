"""period_baselines.py - cross-period reproducibility of BASELINE rankings on the same five disjoint periods as period_replication.py.
Baselines: single run (published pipeline), tail-coef-order single run, empirical chi (q=.95) skeleton, Spearman |rho| skeleton, fixed-order bootstrap frequency; plus RMLM-Bag and FA-RMLM-Bag (recomputed with the same B).
Metric: mean top-30 overlap (directed, skeleton) over the 10 period pairs; also Spearman correlation of full score matrices. Frequency scores are tie-broken by the single-run coefficients of the same data (as in period_replication.py). Chance: directed 1.03, skeleton 2.07.   Output ../results/period_baselines/summary.txt
"""
import itertools, os, argparse
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from rmlm.fast_lib import *
from rmlm.data_prep import load_raw
from method_sweep import freq_matrix, mk_pipe
from factor_robust import resid_losses
from real_replication import topk
from baselines_bench import mat, fixed_bag
from consensus_order import nrm
from baseline_order import tail_coef_scores
from oos_tail_dependence import emp_chi

def main():
    p = argparse.ArgumentParser(); p.add_argument("--B", type=int, default=60); p.add_argument("--out", default="../results/period_baselines"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = load_raw().dropna(); n = 2285; i0 = df.index.get_loc(pd.Timestamp("1989-06-01")); starts = [i0 - n] + [i0 + k * n for k in range(4)]; S = {}; k1, k2 = int(.11 * n), int(.04 * n)
    for nm, s in zip(["P0", "P1", "P2", "P3", "P4"], starts):
        w = df.iloc[s:s + n]; X = np.maximum(-w.values.astype(float) / 100.0, 0.0); rng = np.random.default_rng(1); e0, A0, g0 = pipeline(X, 1.3, 0.1, k1, k2, 0.1); sc = tail_coef_scores(X); chi = emp_chi(X); np.fill_diagonal(chi, 0); R = np.abs(np.corrcoef(rankdata(X, axis=0).T)); np.fill_diagonal(R, 0)
        Atc = nrm(algorithm2(to_frechet(X), [[int(v)] for v in np.argsort(-sc)], k2)); etc = hard_threshold_dag(Atc, 0.1); C1 = np.zeros((30, 30)); C2 = np.zeros((30, 30))
        for (j, i) in e0: C1[j, i] = A0[i, j]
        for (j, i) in etc: C2[j, i] = Atc[i, j]
        S[nm] = {"single": C1, "tc_single": C2, "chi_skel": chi, "rho_skel": R, "fixed_bag": fixed_bag(X, g0, a.B, rng, k2) + 1e-3 * C1, "bag": freq_matrix(X, a.B, rng, mk_pipe(.11, .04, .1)) + 1e-3 * C1}
        Xa = resid_losses(X); ea, Aa, _ = pipeline(Xa, 1.3, 0.1, k1, k2, 0.1); Ca = np.zeros((30, 30))
        for (j, i) in ea: Ca[j, i] = Aa[i, j]
        S[nm]["fa_bag"] = freq_matrix(Xa, a.B, rng, mk_pipe(.11, .04, .1)) + 1e-3 * Ca
        print(nm, "done", flush=True)
    rows = []; off = ~np.eye(30, dtype=bool)
    for m in S["P0"]:
        for (u, v) in itertools.combinations(S, 2):
            Mu, Mv = S[u][m], S[v][m]; r = dict(method=m, A=u, B=v, spearman=spearmanr(Mu[off], Mv[off])[0], skel30=len(topk(Mu, 30, True) & topk(Mv, 30, True)))
            r["dir30"] = np.nan if m in ("chi_skel", "rho_skel") else len(topk(Mu, 30) & topk(Mv, 30)); rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(f"{a.out}/pairs.csv", index=False); G = T.groupby("method")[["dir30", "skel30", "spearman"]].mean().round(3).loc[list(S["P0"])]; G.to_csv(f"{a.out}/summary.csv")
    open(f"{a.out}/summary.txt", "w").write("mean over 10 period pairs; chance dir30=1.03, skel30=2.07\n" + G.to_string()); print(G.to_string())
if __name__ == "__main__":
    main()
