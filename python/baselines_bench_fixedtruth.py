"""[CORRECTED-TRUTH copy of baselines_bench.py: ground truth = min DAG with delta=1e-9 instead of 0] baselines_bench.py - FA-RMLM-Bag against baselines on simulated data with known truth (60 paired replications x 3 settings).
Edge-ranking quality = average precision (AP) of the score of all ordered pairs vs the true minimum DAG (directed) and of unordered pairs (skeleton).
Methods: single = one run of the published pipeline | fa_single = same after market-factor removal | tc_single = single run with a causal-tail-coefficient order (Gnecco-type) |
         chi_skel / rho_skel = empirical tail dependence (q=.95) / Spearman |rho| (skeleton only, no direction) | chi_tc = chi oriented by the tail-coefficient order |
         fixed_bag = bootstrap frequency with the order FIXED to the sample order (the stability check used in the base paper) | bag = RMLM-Bag | fa_bag = FA-RMLM-Bag.
Usage (from python/): python baselines_bench.py --reps 60 --B 30 --cs 0,2,4 --out ../results/baselines     Outputs: baselines_raw_c<c>.csv, summary.txt
"""
import argparse, os, time
import numpy as np, pandas as pd
from scipy.stats import rankdata
from rmlm.fast_lib import *
from method_sweep import freq_matrix, mk_pipe, ap_of
from consensus_order import mbb, nrm
from baseline_order import tail_coef_scores
from factor_robust import resid_losses
from extra_experiments import sim_hidden_add
from oos_tail_dependence import emp_chi

def mat(edges, d):
    S = np.zeros((d, d))
    for (j, i) in edges: S[j, i] = 1
    return S
def fixed_bag(X, groups, B, rng, k2):
    d = X.shape[1]; M = np.zeros((d, d))
    for _ in range(B):
        Xb = mbb(X, 20, rng); M += mat(hard_threshold_dag(nrm(algorithm2(to_frechet(Xb), groups, k2)), 0.1), d)
    return M / B
def main():
    p = argparse.ArgumentParser(); p.add_argument("--reps", type=int, default=60); p.add_argument("--B", type=int, default=30); p.add_argument("--cs", default="0,2,4"); p.add_argument("--out", default="../results/baselines_fixedtruth"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    d, n = 30, 2285; k1, k2 = int(.11 * n), int(.04 * n)
    for c in [float(x) for x in a.cs.split(",")]:
        f = f"{a.out}/baselines_raw_c{c:g}.csv"; rows = pd.read_csv(f).to_dict("records") if os.path.exists(f) else []; done = {r["rep"] for r in rows}
        for rep in range(a.reps):
            if rep in done: continue
            t0 = time.time(); seed = 3000 + rep; X, A, _ = simulate_rmlm(d, n, 0.1, seed=seed) if c == 0 else sim_hidden_add(d, n, 0.1, c, seed); truth = hard_threshold_dag(A, 1e-9); rng = np.random.default_rng(rep); Xa = resid_losses(X)
            e0, _, g0 = pipeline(X, 1.3, 0.1, k1, k2, 0.1); S = {"single": mat(e0, d)}; S["fa_single"] = mat(pipeline(Xa, 1.3, 0.1, k1, k2, 0.1)[0], d)
            sc = tail_coef_scores(X); S["tc_single"] = mat(tc_edges_(X, sc, k2), d); rk = np.empty(d); rk[np.argsort(-sc)] = np.arange(d)
            chi = emp_chi(X); np.fill_diagonal(chi, 0); S["chi_skel"] = chi; R = np.corrcoef(rankdata(X, axis=0).T); np.fill_diagonal(R, 0); S["rho_skel"] = np.abs(R)
            S["chi_tc"] = np.where(rk[:, None] < rk[None, :], chi, 0.0); S["fixed_bag"] = fixed_bag(X, g0, a.B, rng, k2)
            S["bag"] = freq_matrix(X, a.B, rng, mk_pipe(.11, .04, .1)); S["fa_bag"] = freq_matrix(Xa, a.B, rng, mk_pipe(.11, .04, .1))
            for m, M in S.items():
                ap, apk = ap_of(M, truth, d); rows.append(dict(c=c, rep=rep, method=m, AP_directed=(np.nan if m in ("chi_skel", "rho_skel") else ap), AP_skeleton=apk))
            pd.DataFrame(rows).to_csv(f, index=False); print(c, rep, round(time.time() - t0), "s", flush=True)
def tc_edges_(X, sc, k2):
    groups = [[int(v)] for v in np.argsort(-sc)]; return hard_threshold_dag(nrm(algorithm2(to_frechet(X), groups, k2)), 0.1)
def summarize(out):
    import glob
    T = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{out}/baselines_raw_c*.csv"))]); order = ["single", "fa_single", "tc_single", "chi_skel", "rho_skel", "chi_tc", "fixed_bag", "bag", "fa_bag"]; L = []
    for c, g in T.groupby("c"):
        L.append(f"--- c={c:g}  (reps={g.rep.nunique()})  mean +- s.e.   [directed AP | skeleton AP]")
        for m in order:
            h = g[g.method == m]; fm = lambda v: f"{v.mean():.3f}+-{v.std(ddof=1)/np.sqrt(v.count()):.3f}" if v.notna().any() else "   n/a    "
            L.append(f"{m:10s} {fm(h.AP_directed)} | {fm(h.AP_skeleton)}")
    open(f"{out}/summary.txt", "w").write("\n".join(L)); print("\n".join(L))
if __name__ == "__main__":
    import sys
    if "--summarize" in sys.argv: summarize("../results/baselines_fixedtruth")
    else: main()
