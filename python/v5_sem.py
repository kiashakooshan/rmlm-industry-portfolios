"""v5_sem.py - generalization pilot: heavy-tailed ADDITIVE linear SEM (not max-linear). X = (I-B)^-1 eps, eps_i i.i.d. Frechet(alpha=2), B>=0 on a random DAG (density 0.1, weights U(0.3,0.7), node order randomly permuted).
Scenario c=0: no factor; c=2: additive common heavy-tailed factor as in the main benchmark. Truth levels: DIRECT edges (the SEM DAG), ANCESTOR relations (its transitive closure; scored with a directed AP against the closure), SKELETON.
Time-lagged links are NOT tested here (the data are i.i.d.). 10 paired seeds (6000..6009), B=30, d=30, n=2285. PRELIMINARY. Usage (from python/): python v5_sem.py --reps 10 --out ../results/v5/sem
"""
import argparse, os, time
import numpy as np, pandas as pd
from scipy.stats import rankdata
from rmlm.fast_lib import *
from method_sweep import ap_of
from baseline_order import tail_coef_scores
from factor_robust import resid_losses
from oos_tail_dependence import emp_chi
from baselines_bench import mat, tc_edges_
from v5_bench import margin_matrix, bag_L, metrics
from extra_experiments import frechet

def sim_sem(d, n, dens, c, seed):
    rng = np.random.default_rng(seed); perm = rng.permutation(d); B = np.zeros((d, d))
    for a in range(d):
        for b in range(a):
            if rng.random() < dens: B[perm[a], perm[b]] = rng.uniform(0.3, 0.7)      # edge perm[b] -> perm[a]
    eps = frechet(rng, (n, d)); X = np.linalg.solve(np.eye(d) - B, eps.T).T
    if c > 0: X = X + c * rng.uniform(0.3, 1.0, d)[None] * frechet(rng, n)[:, None]
    direct = {(j, i) for i in range(d) for j in range(d) if B[i, j] > 0}; R = np.linalg.matrix_power(np.eye(d) + (B > 0), d) > 0; anc = {(j, i) for i in range(d) for j in range(d) if i != j and R[i, j]}
    return X, direct, anc
def main():
    p = argparse.ArgumentParser(); p.add_argument("--reps", type=int, default=10); p.add_argument("--B", type=int, default=30); p.add_argument("--out", default="../results/v5/sem"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True); d, n = 30, 2285; k1, k2 = int(.11 * n), int(.04 * n); rows = []
    for c in (0.0, 2.0):
        for rep in range(a.reps):
            X, direct, anc = sim_sem(d, n, 0.1, c, 6000 + rep); Xa = resid_losses(X); S = {}
            e0, A0, _ = pipeline(X, 1.3, 0.1, k1, k2, 0.1); S["single_binary"] = (mat(e0, d), e0); S["single_cont_margin"] = (margin_matrix(A0)[0], e0)
            sc = tail_coef_scores(X); etc = tc_edges_(X, sc, k2); S["tc_order_single_binary"] = (mat(etc, d), etc); rk = np.empty(d); rk[np.argsort(-sc)] = np.arange(d); chi = emp_chi(X); np.fill_diagonal(chi, 0); S["chi_tc_order"] = (np.where(rk[:, None] < rk[None, :], chi, 0.0), None)
            R = np.abs(np.corrcoef(rankdata(X, axis=0).T)); np.fill_diagonal(R, 0); S["rank_corr(skeleton only)"] = (R, None)
            F = bag_L(X, a.B, 20, 7 + rep); S["bag_L20"] = (F, {(j, i) for j in range(d) for i in range(d) if F[j, i] >= .5}); F = bag_L(Xa, a.B, 20, 7 + rep); S["fa_bag_L20"] = (F, {(j, i) for j in range(d) for i in range(d) if F[j, i] >= .5})
            for m, (M, e) in S.items():
                apd, aps = ap_of(M, direct, d); apa = ap_of(M, anc, d)[0]; P, Rc, F1, SHD = metrics(e, direct) if e is not None else (np.nan,) * 4
                rows.append(dict(c=c, rep=rep, seed=6000 + rep, method=m, AP_direct=(np.nan if "skeleton only" in m else apd), AP_ancestor=(np.nan if "skeleton only" in m else apa), AP_skeleton=aps, precision=P, recall=Rc, F1=F1, SHD=SHD, n_true_direct=len(direct), n_true_ancestor=len(anc)))
            pd.DataFrame(rows).to_csv(f"{a.out}/sem_raw.csv", index=False); print(c, rep, flush=True)
    T = pd.DataFrame(rows); G = T.groupby(["c", "method"])[["AP_direct", "AP_ancestor", "AP_skeleton", "F1", "SHD"]].agg(["mean"]).round(3); G.to_csv(f"{a.out}/sem_summary.csv"); print(G.to_string())
if __name__ == "__main__":
    main()
