"""v5_bench.py - V5 pilot: fair continuous-score baseline + ablations (block length, fixed vs re-estimated order, OLS vs PCA factor removal, oracle factor removal as DIAGNOSTIC only).
10 paired seeds (5000..5009) per scenario, B=30, d=30, n=2285, density 0.1, factor c in {0,2,4}. Results are PRELIMINARY. Seeds are disjoint from earlier tuning (950+) and the headline benchmark (3000+).
All methods share the same data and the same bootstrap RNG seed (common random numbers). Thresholded-graph metrics (P/R/F1/SHD): single-run methods use delta=0.1; bagged methods use selection frequency >= 0.5.
Usage (from python/): python v5_bench.py --reps 10 --cs 0,2,4 --out ../results/v5/bench
"""
import argparse, os, time
import numpy as np, pandas as pd
from rmlm.fast_lib import *
from method_sweep import ap_of
from consensus_order import mbb, nrm
from factor_robust import resid_losses
from baselines_bench import mat, fixed_bag

TRUTH_DELTA = 1e-9   # CORRECTED ground truth: delta=0 keeps ~11 float-noise 'redundant' edges (see results/v5/audit)
def margin_matrix(A):
    d = A.shape[0]; M = np.zeros((d, d)); C = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            if i == j or A[i, j] <= 0: continue
            best = max([A[i, m] * A[m, j] / A[m, m] for m in range(d) if m not in (i, j) and A[i, m] > 0 and A[m, j] > 0 and A[m, m] > 0] + [0.0])
            M[j, i] = A[i, j] - best; C[j, i] = A[i, j]
    return M, C
def pca_resid(X):
    Xc = X - X.mean(0); f = np.linalg.svd(Xc, full_matrices=False)[2][0]; f = Xc @ f; beta = (Xc * f[:, None]).sum(0) / (f @ f); return np.maximum(X - np.outer(f, beta), 0)
def sim_add_oracle(d, n, dens, c, seed):
    """identical to extra_experiments.sim_hidden_add but also returns the true factor (for the oracle DIAGNOSTIC only)"""
    from extra_experiments import frechet
    rng = np.random.default_rng(seed); _, A, _ = simulate_rmlm(d, n, dens, seed=seed); Z = frechet(rng, (n, d)); X0 = (Z[:, None, :] * A[None]).max(axis=2); u = rng.uniform(0.3, 1.0, d); M = frechet(rng, n)
    return X0 + c * u[None] * M[:, None], A, u, M
def bag_L(X, B, L, seed, k1=.11, k2=.04, delta=.1):
    rng = np.random.default_rng(seed); d = X.shape[1]; F = np.zeros((d, d))
    for _ in range(B):
        Xb = mbb(X, L, rng)
        for (j, i) in pipeline(Xb, 1.3, 0.1, int(k1 * len(Xb)), int(k2 * len(Xb)), delta)[0]: F[j, i] += 1
    return F / B
def metrics(edges, truth):
    e, t = set(edges), set(truth); tp = len(e & t); P = tp / len(e) if e else np.nan; R = tp / len(t) if t else np.nan; F = 2 * P * R / (P + R) if e and tp else 0.0; return P, R, F, len(e ^ t)
def run_one(c, rep, B, rows, out):
    d, n = 30, 2285; seed = 5000 + rep; k1, k2 = int(.11 * n), int(.04 * n)
    X, A, u, Mf = sim_add_oracle(d, n, 0.1, c, seed) if c > 0 else (*simulate_rmlm(d, n, 0.1, seed=seed)[:2], None, None)
    truth = hard_threshold_dag(A, TRUTH_DELTA); truth_old = hard_threshold_dag(A, 0.0); Xa, Xp = resid_losses(X), pca_resid(X); Xo = (X - c * u[None] * Mf[:, None]) if c > 0 else X
    def add(name, M, edges, t0):
        ap, apk = ap_of(M, truth, d); P, R, F, S = metrics(edges, truth); rows.append(dict(c=c, rep=rep, seed=seed, method=name, AP_dir=ap, AP_skel=apk, AP_dir_oldtruth_delta0=ap_of(M, truth_old, d)[0], n_truth=len(truth), n_truth_old=len(truth_old), precision=P, recall=R, F1=F, SHD=S, n_edges=len(edges), runtime_s=round(time.time() - t0, 2)))
    for tag, Xv in (("", X), ("fa_", Xa)):
        t0 = time.time(); e0, A0, g0 = pipeline(Xv, 1.3, 0.1, k1, k2, 0.1); Mg, Cf = margin_matrix(A0); add(tag + "single_binary", mat(e0, d), e0, t0); add(tag + "single_cont_margin", Mg, e0, t0); add(tag + "single_cont_coef", Cf, e0, t0)
        for L in (5, 20, 40):
            t0 = time.time(); F = bag_L(Xv, B, L, 7 + rep); add(f"{tag}bag_L{L}", F, {(j, i) for j in range(d) for i in range(d) if F[j, i] >= 0.5}, t0)
        t0 = time.time(); F = fixed_bag(Xv, g0, B, np.random.default_rng(7 + rep), k2); add(tag + "bag_fixedorder_L20", F, {(j, i) for j in range(d) for i in range(d) if F[j, i] >= 0.5}, t0)
    t0 = time.time(); F = bag_L(Xp, B, 20, 7 + rep); add("fa_pca_bag_L20", F, {(j, i) for j in range(d) for i in range(d) if F[j, i] >= 0.5}, t0)
    t0 = time.time(); F = bag_L(Xo, B, 20, 7 + rep); add("ORACLE_factor_removed_bag_L20(diagnostic)", F, {(j, i) for j in range(d) for i in range(d) if F[j, i] >= 0.5}, t0)
def main():
    p = argparse.ArgumentParser(); p.add_argument("--reps", type=int, default=10); p.add_argument("--B", type=int, default=30); p.add_argument("--cs", default="0,2,4"); p.add_argument("--out", default="../results/v5/bench"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    for c in [float(x) for x in a.cs.split(",")]:
        f = f"{a.out}/bench_c{c:g}.csv"; rows = pd.read_csv(f).to_dict("records") if os.path.exists(f) else []; done = {r["rep"] for r in rows}
        for rep in range(a.reps):
            if rep in done: continue
            t0 = time.time(); run_one(c, rep, a.B, rows, a.out); pd.DataFrame(rows).to_csv(f, index=False); print(c, rep, round(time.time() - t0), "s", flush=True)
if __name__ == "__main__":
    main()
