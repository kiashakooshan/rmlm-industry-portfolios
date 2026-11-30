"""oos_tail_dependence.py - out-of-sample accuracy proxy on REAL data (there is no true graph, but there is a future).
Train on a window, predict which pairs of industries will have joint extreme losses in the following window.
Predictors of the pair-wise tail dependence (all built from the training window only):
  emp      : nonparametric chi_ij at q=0.95 (model-free reference)
  rmlm     : chi_ij implied by the single-run RMLM, chi = sum_k min(a_ik^2, a_jk^2)
  bagged   : chi implied by RMLM, averaged over B block-bootstrap resamples of the training window
  cons     : chi implied by RMLM with the consensus order (B_in resamples)
  corr     : Spearman rank correlation of the losses (ordinary dependence, no tail focus)
  mktrm    : RMLM chi after removing the equal-weighted market return (needs --raw)
Outcome: joint exceedance rate of each pair in the test window, thresholds = training 95% quantile of each series.
Metrics (over the 435 pairs): Spearman rank correlation between predictor and outcome, and overlap of the predicted top-30 pairs with the observed top-30.
Usage (from python/): python oos_tail_dependence.py --csv ../data/processed/X_losses.csv --start 1989-06-01 --end 1998-06-15 --raw ../data/raw/30_Industry_Portfolios_Daily.csv
Outputs -> ../results/oos/
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rmlm.fast_lib import *
from consensus_order import consensus_rank, groups_from_rank, mbb, nrm
from extra_experiments import chi_from_A
from garch_filter import read_french

def emp_chi(X, q=.95):
    U = rankdata(X, axis=0) / (len(X) + 1.0); d = X.shape[1]; H = (U > q).astype(float); return (H.T @ H) / len(X) / (1 - q)
def A_of(X, kA, ko, groups=None):
    if groups is None: return pipeline(X, 1.3, 0.1, ko, kA, 0.1)[1]
    return nrm(algorithm2(to_frechet(X), groups, kA))
def market_removed_losses(R):
    r = R.values.astype(float); m = r.mean(axis=1); res = np.column_stack([r[:, j] - np.polyfit(m, r[:, j], 1)[0] * m for j in range(r.shape[1])]); return np.maximum(-res, 0)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--csv", required=True); p.add_argument("--start"); p.add_argument("--end"); p.add_argument("--raw")
    p.add_argument("--B", type=int, default=30); p.add_argument("--Bin", type=int, default=15); p.add_argument("--out", default="../results/oos"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.csv, index_col=0, parse_dates=True).loc[a.start:a.end]; names = list(df.columns); X = df.values.astype(float); n, d = X.shape; iu = np.triu_indices(d, 1)
    Xm = None
    if a.raw: Xm = market_removed_losses(read_french(a.raw).loc[a.start:a.end].reindex(df.index).fillna(0.0))
    rows = []; rng = np.random.default_rng(0); S = 252
    for (tr, te) in ((5, 2), (3, 2)):
        for o in range(0, n - (tr + te) * S + 1, S):
            Xtr, Xte = X[o:o + tr * S], X[o + tr * S:o + (tr + te) * S]; ko, kA = int(.11 * len(Xtr)), int(.04 * len(Xtr))
            thr = np.quantile(Xtr, .95, axis=0); Ex = (Xte > thr).astype(float); y = ((Ex.T @ Ex) / len(Xte))[iu]
            pred = {"emp": emp_chi(Xtr)[iu]}
            pred["rmlm"] = chi_from_A(A_of(Xtr, kA, ko))[iu]
            pred["bagged"] = np.mean([chi_from_A(A_of(mbb(Xtr, 20, rng), kA, ko))[iu] for _ in range(a.B)], axis=0)
            m = consensus_rank(Xtr, a.Bin, 20, rng, ko); pred["cons"] = chi_from_A(A_of(Xtr, kA, ko, groups_from_rank(m)))[iu]
            pred["corr"] = np.array(pd.DataFrame(Xtr).corr(method="spearman").values)[iu]
            if Xm is not None: pred["mktrm"] = chi_from_A(A_of(Xm[o:o + tr * S], kA, ko))[iu]
            top = lambda v: set(np.argsort(-v)[:30]); ty = top(y)
            for k, v in pred.items(): rows.append(dict(train_years=tr, test_years=te, origin=o // S, method=k, spearman=spearmanr(v, y)[0], top30_overlap=len(top(v) & ty)))
            print(tr, te, o // S, {k: round(spearmanr(v, y)[0], 3) for k, v in pred.items()}, flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{a.out}/oos_results.csv", index=False)
    G = T.groupby(["train_years", "method"]).agg(spearman=("spearman", "mean"), top30=("top30_overlap", "mean"), origins=("origin", "count")).round(3); G.to_csv(f"{a.out}/oos_summary.csv"); print(G.to_string())
    open(f"{a.out}/oos_summary.txt", "w").write("out-of-sample prediction of pair-wise joint exceedances (q=0.95, test = 2 years after the training window); mean over origins\n" + G.to_string())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, tr in enumerate((5, 3)):
        g = G.loc[tr]; ax[k].bar(g.index, g.spearman, color="#14325c"); ax[k].set_title(f"train {tr} y -> test 2 y: Spearman with observed joint exceedances", fontsize=9); ax[k].tick_params(axis="x", labelsize=8)
    plt.tight_layout(); plt.savefig(f"{a.out}/fig_oos.png", dpi=200)
if __name__ == "__main__":
    main()
