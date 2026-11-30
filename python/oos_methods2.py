"""oos_methods2.py - search for a better estimator of pair-wise extreme co-movement, judged out of sample.
Part A (real data, as oos_tail_dependence.py): predictors built on the training window only; outcome = joint exceedances of each pair in the next 2 years.
  emp, corr, rmlm, bagged        : as before
  factor      : tail-beta product b_i*b_j, b_i = P(L_i > q_i | market loss > its q) estimated in training (one-factor tail model)
  fac+resid   : z(factor) + lam*z(bagged RMLM chi on market-removed losses)   (two-layer model, lam = 0.5 and 1)
  emp+corr    : rank average of emp and corr (reference combination WITHOUT the RMLM)
  emp+corr+bag: rank average of emp, corr and bagged RMLM  (does the RMLM add anything?)
  emp+bag, corr+bag : pair-wise rank averages
Part B (simulation, model TRUE): correlation of chi estimates with the true chi for window lengths 3 and 5 years: emp vs rmlm vs bagged. When does the model help?
Usage (from python/): python oos_methods2.py --csv ../data/processed/X_losses.csv --start 1989-06-01 --end 1998-06-15 --raw ../data/raw/30_Industry_Portfolios_Daily.csv
Outputs -> ../results/oos_methods2/
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from rmlm.fast_lib import *
from consensus_order import mbb
from extra_experiments import chi_from_A
from oos_tail_dependence import emp_chi, A_of
from garch_filter import read_french

def z(v): return (rankdata(v) - 0.5) / len(v)
def tail_beta(Xtr, mkt, q=.95):
    thr = np.quantile(Xtr, q, axis=0); tm = np.quantile(mkt, q); ex = mkt > tm
    return np.array([np.mean(Xtr[ex, j] > thr[j]) for j in range(Xtr.shape[1])])

def main():
    p = argparse.ArgumentParser(); p.add_argument("--csv", required=True); p.add_argument("--start"); p.add_argument("--end"); p.add_argument("--raw", required=True)
    p.add_argument("--B", type=int, default=30); p.add_argument("--out", default="../results/oos_methods2"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.csv, index_col=0, parse_dates=True).loc[a.start:a.end]; X = df.values.astype(float); n, d = X.shape; iu = np.triu_indices(d, 1)
    R = read_french(a.raw).loc[a.start:a.end].reindex(df.index).fillna(0.0); r = R.values.astype(float); m = r.mean(axis=1); mkt = np.maximum(-m, 0)
    resid = np.maximum(-np.column_stack([r[:, j] - np.polyfit(m, r[:, j], 1)[0] * m for j in range(d)]), 0)
    rng = np.random.default_rng(1); S = 252; rows = []
    for (tr, te) in ((5, 2), (3, 2)):
        for o in range(0, n - (tr + te) * S + 1, S):
            sl = slice(o, o + tr * S); Xtr, Xte = X[sl], X[o + tr * S:o + (tr + te) * S]; ko, kA = int(.11 * len(Xtr)), int(.04 * len(Xtr))
            thr = np.quantile(Xtr, .95, axis=0); Ex = (Xte > thr).astype(float); y = ((Ex.T @ Ex) / len(Xte))[iu]
            P = {"emp": emp_chi(Xtr)[iu], "corr": pd.DataFrame(Xtr).corr(method="spearman").values[iu]}
            P["rmlm"] = chi_from_A(A_of(Xtr, kA, ko))[iu]; P["bagged"] = np.mean([chi_from_A(A_of(mbb(Xtr, 20, rng), kA, ko))[iu] for _ in range(a.B)], axis=0)
            b = tail_beta(Xtr, mkt[sl]); P["factor"] = np.outer(b, b)[iu]
            Rb = np.mean([chi_from_A(A_of(mbb(resid[sl], 20, rng), kA, ko))[iu] for _ in range(a.B)], axis=0)
            for lam in (0.5, 1.0): P[f"fac+resid(l={lam})"] = z(P["factor"]) + lam * z(Rb)
            P["emp+corr"] = z(P["emp"]) + z(P["corr"]); P["emp+corr+bag"] = z(P["emp"]) + z(P["corr"]) + z(P["bagged"]); P["emp+bag"] = z(P["emp"]) + z(P["bagged"]); P["corr+bag"] = z(P["corr"]) + z(P["bagged"])
            P["emp+corr+factor"] = z(P["emp"]) + z(P["corr"]) + z(P["factor"])
            top = lambda v: set(np.argsort(-v)[:30]); ty = top(y)
            for k, v in P.items(): rows.append(dict(train_years=tr, origin=o // S, method=k, spearman=spearmanr(v, y)[0], top30=len(top(v) & ty)))
            print(tr, o // S, {k: round(spearmanr(v, y)[0], 3) for k, v in P.items()}, flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{a.out}/partA_real.csv", index=False)
    G = T.groupby(["train_years", "method"]).agg(spearman=("spearman", "mean"), top30=("top30", "mean")).round(3); G.to_csv(f"{a.out}/partA_summary.csv"); print(G.to_string())
    # Part B
    rows = []
    for tr in (3, 5):
        for dens in (0.05, 0.1, 0.2):
            for rep in range(4):
                Xs, As, _ = simulate_rmlm(30, 2285, dens, seed=300 + 10 * rep + int(dens * 100)); chiT = chi_from_A(As)[iu]; Xw = Xs[:tr * S]; ko, kA = int(.11 * len(Xw)), int(.04 * len(Xw))
                e = emp_chi(Xw)[iu]; s1 = chi_from_A(A_of(Xw, kA, ko))[iu]; bg = np.mean([chi_from_A(A_of(mbb(Xw, 20, rng), kA, ko))[iu] for _ in range(a.B)], axis=0)
                for k, v in (("emp", e), ("rmlm", s1), ("bagged", bg), ("emp+bag", z(e) + z(bg))): rows.append(dict(train_years=tr, density=dens, rep=rep, method=k, spearman_true=spearmanr(v, chiT)[0], pearson_true=np.corrcoef(v, chiT)[0, 1]))
    TB = pd.DataFrame(rows); TB.to_csv(f"{a.out}/partB_sim.csv", index=False); GB = TB.groupby(["train_years", "method"]).agg(spearman_true=("spearman_true", "mean"), pearson_true=("pearson_true", "mean")).round(3); GB.to_csv(f"{a.out}/partB_summary.csv"); print(GB.to_string())
    open(f"{a.out}/summary.txt", "w").write("PART A real data, out-of-sample Spearman with observed joint exceedances (mean over origins)\n" + G.to_string() + "\n\nPART B simulation (model true), correlation of the chi estimate with the TRUE chi\n" + GB.to_string())
if __name__ == "__main__":
    main()
