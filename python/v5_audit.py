"""v5_audit.py - quick numerical audit of the simulation ground truth, orientation, marginal transform and metrics. Writes ../results/v5/audit/audit.txt"""
import os, numpy as np, pandas as pd
from rmlm.fast_lib import *
from method_sweep import ap_of
from rmlm.data_prep import load_raw, to_losses
os.makedirs("../results/v5/audit", exist_ok=True); L = []
d, n = 30, 2285
# 1 ground truth: tolerance sensitivity and orientation
diff = []; sub = []; flip = []
for s in range(5000, 5020):
    X, A, C = simulate_rmlm(d, n, 0.1, seed=s); t0 = hard_threshold_dag(A, 0.0); t1 = hard_threshold_dag(A, 1e-9); t2 = hard_threshold_dag(A, 1e-6)
    diff.append((len(t0), len(t1), len(t2))); sub.append(all(C[i, j] > 0 for (j, i) in t0)); anc = reach_edges(A); flip.append(sum((i, j) in anc for (j, i) in t0))
D = np.array(diff); L.append(f"[1] truth edges, 20 seeds: delta=0: mean {D[:,0].mean():.1f}; delta=1e-9: {D[:,1].mean():.1f}; delta=1e-6: {D[:,2].mean():.1f}; seeds where delta=0 differs from 1e-9: {(D[:,0]!=D[:,1]).sum()}")
L.append(f"[1] every truth edge (j->i) is a generating edge C[i,j]>0: {all(sub)}; truth edges pointing against the ancestor relation: {sum(flip)}")
# 2 coefficient recovery with TRUE order (sanity of Algorithm 2), and order recovery of Algorithm 1 on clean max-linear data
X, A, C = simulate_rmlm(d, n, 0.1, seed=5000); Xf = to_frechet(X); true_groups = [[v] for v in range(d - 1, -1, -1)]; Ah = algorithm2(Xf, true_groups, int(.04 * n)); L.append(f"[2] Algorithm 2 with the TRUE order: mean |A_hat - A| = {np.abs(Ah - A).mean():.4f} (mean A = {A.mean():.4f}); edges at delta=0.1 vs truth: P/R = {tuple(round(v,2) for v in prec_rec(hard_threshold_dag(Ah,0.1), hard_threshold_dag(A,0.0)))}")
g = algorithm1(Xf, 1.3, 0.1, int(.11 * n)); rk = np.empty(d); [rk.__setitem__(v, k) for k, gg in enumerate(g) for v in gg]; anc = reach_edges(A); L.append(f"[2] Algorithm 1 on clean max-linear data: ancestor pairs ordered correctly (ancestor in an earlier or equal generation): {np.mean([rk[j] <= rk[i] for (j, i) in anc]):.3f}; strictly: {np.mean([rk[j] < rk[i] for (j, i) in anc]):.3f}; generations: {len(g)}")
# 3 estimated-edge orientation on clean data vs truth
e0, A0, _ = pipeline(X, 1.3, 0.1, int(.11 * n), int(.04 * n), 0.1); t = hard_threshold_dag(A, 0.0); rev = sum((i, j) in t for (j, i) in e0); L.append(f"[3] single run on clean data: {len(e0)} edges, {len(set(e0)&t)} correct, {rev} reversed relative to truth, {len(set(e0)-t)-rev} other false")
# 4 Frechet transform: ties on real losses
Xr = pd.read_csv("../data/processed/X_losses.csv", index_col=0).values; L.append(f"[4] real losses {Xr.shape}: share of exact zeros {np.mean(Xr==0):.2f}; ties get distinct ranks by row order inside the transform (affects only the bulk, extremes are unaffected)")
mx = to_frechet(np.random.default_rng(1).standard_normal((2000, 3)))[:, 0]; L.append(f"[4] Frechet(2) transform: max {mx.max():.1f} vs theoretical quantile {(-np.log(2000/2001))**-0.5:.1f}; median {np.median(mx):.3f} vs {(np.log(2))**-0.5:.3f}")
# 5 metric sanity: AP of perfect, random, reversed
tr = hard_threshold_dag(A, 0.0); M = np.zeros((d, d)); [M.__setitem__(e, 1.0) for e in tr]; Mr = M.T.copy(); rng = np.random.default_rng(0); Mn = rng.random((d, d))
L.append(f"[5] AP directed: perfect {ap_of(M,tr,d)[0]:.3f}, all-edges-reversed {ap_of(Mr,tr,d)[0]:.3f} (skeleton {ap_of(Mr,tr,d)[1]:.3f}), random {np.mean([ap_of(rng.random((d,d)),tr,d)[0] for _ in range(50)]):.3f} vs density {len(tr)/(d*(d-1)):.3f}")
# 6 randomness / leakage notes
L.append("[6] seeds: data seeds 5000-5009 (V5), 3000-3059 (headline), 950-953 (component sweep/tuning); bootstrap RNG seed 7+rep shared across methods (common random numbers). Pipeline hyperparameters (k1=0.11n, k2=0.04n, delta=0.1, a=1.3, eps=0.1) were fixed before V5 and not tuned on V5 seeds; the factor proxy is computed from the evaluated data only (no ground truth); bootstrap re-ranks to Frechet inside every resample (no leakage across resamples).")
open("../results/v5/audit/audit.txt", "w").write("\n".join(L)); print("\n".join(L))
