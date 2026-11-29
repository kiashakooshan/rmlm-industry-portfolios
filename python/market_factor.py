"""market_factor.py - test the 'common factor' explanation of the misfit / instability.
Hypothesis: a market-wide factor makes extreme losses co-occur everywhere (so the finite-atom RMLM does not fit and the order is unstable).
Remove it: regress each industry's return on the equal-weighted market return (OLS beta over the window), keep the residual, take losses max(-resid,0)
(variant 'resid'), and optionally GARCH-filter the residuals first (variant 'resid+garch'). Then repeat: fit test T, edge counts, nested bootstrap with the three
order schemes (full / fixed / consensus), Kendall tau of the order, source frequency of Mines/Coal (via consensus rank).
Usage (from python/):
  python market_factor.py --raw ../data/raw/30_Industry_Portfolios_Daily.csv --start 1989-06-01 --end 1998-06-15 --bout 40 --bin 20 --reps 30
Outputs -> ../results/market_factor/
"""
import argparse, os
import numpy as np, pandas as pd
from garch_filter import read_french, fit_garch
from consensus_order import run, nstable
from rmlm.fast_lib import *
import experiments_all as E

def gof(X, reps, q=.95):
    n, d = X.shape; obs = E.gof_stat(X, q=q); Xf = to_frechet(X); A = algorithm2(Xf, algorithm1(Xf, 1.3, 0.1, int(.11 * n)), int(.04 * n))
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    ref = [E.gof_stat(sample_from_A(A, n, np.random.default_rng(r)), q=q, seed=r) for r in range(reps)]
    return obs, float(np.mean(ref)), float(np.quantile(ref, .95))

def main():
    p = argparse.ArgumentParser(); p.add_argument("--raw", required=True); p.add_argument("--start"); p.add_argument("--end")
    p.add_argument("--bout", type=int, default=40); p.add_argument("--bin", type=int, default=20); p.add_argument("--reps", type=int, default=30)
    p.add_argument("--block", type=int, default=20); p.add_argument("--delta", type=float, default=0.1); p.add_argument("--out", default="../results/market_factor")
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    R = read_french(a.raw).loc[a.start:a.end].fillna(0.0); names = list(R.columns); r = R.values.astype(float); m = r.mean(axis=1)
    resid = np.column_stack([r[:, j] - np.polyfit(m, r[:, j], 1)[0] * m for j in range(r.shape[1])])
    resid_g = np.column_stack([fit_garch(resid[:, j])[0] for j in range(r.shape[1])])
    variants = {"raw losses": np.maximum(-r, 0), "market removed": np.maximum(-resid, 0), "market removed + GARCH": np.maximum(-resid_g, 0)}
    rows = []; out = open(f"{a.out}/summary.txt", "w")
    def say(s): print(s, flush=True); out.write(s + "\n")
    say(f"n={len(r)}, B_out={a.bout}, B_in={a.bin}, gof reps={a.reps}; market = equal-weighted mean of the 30 returns")
    for lab, X in variants.items():
        T, mu, q95 = gof(X, a.reps); res = run(X, a.bout, a.bin, a.block, a.delta, 0, os.cpu_count()); B = res["B"]
        mr = pd.Series(res["m0"], index=names).sort_values(); src = {k: float(np.mean([rr[4][names.index(k)] < 0.5 for rr in res["res"]])) for k in ("Mines", "Coal")}
        row = dict(variant=lab, fit_T=T, fit_ref_mean=mu, fit_q95=q95, fit_rejected=T > q95, edges_single=len(res["e_single"]), edges_consensus=len(res["e_cons"]))
        for t in (.5, .7): 
            for k in ("full", "fixed", "cons"): row[f"stable{t}_{k}"] = nstable(res["cnt"][k], B, t)
        row.update(tau_alg1=res["tau_full"], tau_cons=res["tau_cons"], mines_gen0_cons=src["Mines"], coal_gen0_cons=src["Coal"], first3=", ".join(mr.index[:3]))
        rows.append(row); say(str(row))
    T_ = pd.DataFrame(rows); T_.to_csv(f"{a.out}/market_factor_results.csv", index=False); out.close()
if __name__ == "__main__":
    main()
