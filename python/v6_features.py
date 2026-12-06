"""v6_features.py - Task 2: generate graphs and extract OBSERVABLE per-ordered-pair features (no node ids, no true order, no true factor strength; node labels randomly permuted).
Graph generator: structure in {er, hub, layered}, density in {0.05,0.1,0.15}, additive common factor c in {0,1,2,4}; d=30, n=2285. Split by graph id: train 8000-8079, val 8100-8119, test 8200-8229 (disjoint from all earlier seeds).
Features for pair (j->i): freq_raw, freq_adj, rev_raw, rev_adj, margin_raw, margin_adj, coef_raw, coef_adj, order_stab_raw, order_stab_adj, chi, |rho|, tail-coef difference (raw), tail-coef difference (adj), |PC1 loading| of j and of i, out-strength(j), in-strength(i) (adjusted frequencies),
and three graph-level observable diagnostics: PC1 explained variance share, mean chi over pairs, mean number of edges at freq>=0.5 (adjusted). B=20 bootstraps per data version (raw and market-adjusted); identical for all compared methods.
Usage: python v6_features.py --split train|val|test|sem --workers 2"""
import argparse, os, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import rankdata
from rmlm.fast_lib import *
from factor_robust import resid_losses
from consensus_order import mbb
from baseline_order import tail_coef_scores
from oos_tail_dependence import emp_chi
from v5_bench import margin_matrix
from v6_common import *
FEATS = ["freq_raw", "freq_adj", "rev_raw", "rev_adj", "margin_raw", "margin_adj", "coef_raw", "coef_adj", "ostab_raw", "ostab_adj", "chi", "rho", "tc_raw", "tc_adj", "pc1_j", "pc1_i", "outstr_j", "instr_i", "g_pc1share", "g_chi_mean", "g_edges_adj"]
SPLITS = {"train": range(8000, 8080), "val": range(8100, 8120), "test": range(8200, 8230)}

def gen_C(d, structure, dens, rng):
    C = np.zeros((d, d)); hubs = set(rng.choice(d, 3, replace=False).tolist()); L = 5; layer = np.minimum(np.arange(d) * L // d, L - 1)
    for i in range(d):
        C[i, i] = rng.uniform(0.5, 1.3)
        for k in range(i + 1, d):
            if structure == "er": p = dens
            elif structure == "hub": p = min(0.6, dens * 4) if k in hubs else dens * 0.4
            else: p = min(0.9, dens * (L - 1) / 1.0 * 1.0) if layer[k] == layer[i] + 1 else 0.0       # layered: parents only in the next layer
            if rng.random() < p: C[i, k] = rng.uniform(0.3, 1.4)
    return C
def make_graph(gid):
    rng = np.random.default_rng(gid); structure = ["er", "hub", "layered"][int(rng.integers(3))]; dens = float(rng.choice([0.05, 0.1, 0.15])); c = float(rng.choice([0.0, 1.0, 2.0, 4.0])); d, n = 30, 2285
    A = A_from_C(gen_C(d, structure, dens, rng)); perm = rng.permutation(d); A = A[np.ix_(perm, perm)]                   # random node labels
    X = sample_from_A(A, n, rng)
    if c > 0:
        from extra_experiments import frechet
        X = X + c * rng.uniform(0.3, 1.0, d)[None] * frechet(rng, n)[:, None]
    return X, hard_threshold_dag(A, TRUTH_DELTA), reach_edges(A), dict(gid=gid, structure=structure, density=dens, c=c)
def boot(X, B, seed):
    rng = np.random.default_rng(seed); d = X.shape[1]; n = len(X); e0, A0, g0 = pipeline(X, 1.3, 0.1, int(.11 * n), int(.04 * n), 0.1); Mg, Cf = margin_matrix(A0); F = np.zeros((d, d)); O = np.zeros((d, d))
    for _ in range(B):
        eb, _, gb = pipeline(mbb(X, 20, rng), 1.3, 0.1, int(.11 * n), int(.04 * n), 0.1)
        for (j, i) in eb: F[j, i] += 1
        rk = np.zeros(d)
        for g, nodes in enumerate(gb):
            for v in nodes: rk[v] = g
        O += (rk[:, None] < rk[None, :])
    return F / B, O / B, Mg, Cf
def features(X, B=20, seed=0):
    d = X.shape[1]; Xa = resid_losses(X); Fr, Or, Mr, Cr = boot(X, B, seed); Fa, Oa, Ma, Ca = boot(Xa, B, seed); chi = emp_chi(X); np.fill_diagonal(chi, 0); R = np.abs(np.corrcoef(rankdata(X, axis=0).T)); np.fill_diagonal(R, 0)
    sr, sa = tail_coef_scores(X), tail_coef_scores(Xa); Z = (rankdata(X, axis=0) - rankdata(X, axis=0).mean(0)); u, s, vt = np.linalg.svd(Z / Z.std(0), full_matrices=False); load = np.abs(vt[0]); share = s[0] ** 2 / (s ** 2).sum()
    J, I = np.meshgrid(np.arange(d), np.arange(d), indexing="ij"); off = ~np.eye(d, dtype=bool)
    cols = [Fr, Fa, Fr.T, Fa.T, Mr, Ma, Cr, Ca, Or, Oa, chi, R, sr[J] - sr[I], sa[J] - sa[I], load[J], load[I], Fa.sum(1)[J], Fa.sum(0)[I], np.full((d, d), share), np.full((d, d), chi[off].mean()), np.full((d, d), (Fa >= .5).sum())]
    return np.stack([c[off] for c in cols], axis=1), off                           # (d*(d-1), n_features) in row-major order of ordered pairs (j,i)
def work(gid):
    f = f"../results/v6/features/g{gid}.npz"
    if os.path.exists(f): return gid
    t0 = time.time(); X, truth, anc, meta = make_graph(gid); d = X.shape[1]; F, off = features(X, 20, gid); y = np.zeros((d, d), bool); ya = np.zeros((d, d), bool)
    for (j, i) in truth: y[j, i] = True
    for (j, i) in anc: ya[j, i] = True
    np.savez_compressed(f, F=F, y=y[off], y_anc=ya[off], meta=np.array([meta["structure"], meta["density"], meta["c"]], dtype=object), runtime=time.time() - t0); return gid
def main():
    p = argparse.ArgumentParser(); p.add_argument("--split", default="train"); p.add_argument("--workers", type=int, default=2); p.add_argument("--limit", type=int, default=10 ** 9); a = p.parse_args(); os.makedirs("../results/v6/features", exist_ok=True)
    ids = list(SPLITS[a.split])[:a.limit]
    with Pool(a.workers) as P:
        for g in P.imap_unordered(work, ids): print("done", g, flush=True)
if __name__ == "__main__":
    main()
