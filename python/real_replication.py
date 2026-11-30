"""real_replication.py - real-data check of the bagged edge ranking: do the edges an estimator ranks highest in one window reappear among the highest-ranked edges in the NEXT window?
Rankings per window: coef = single-run coefficient a_ij (ranking available without bootstrap); freq = full block-bootstrap selection frequency (ties broken by coefficient);
fixedfreq = bootstrap frequency with the window's own order held fixed; cons = bootstrap frequency under the consensus order is not used here (cost).
Metric: overlap of top-K directed edges between consecutive windows (K=20, 30), and of top-K skeleton pairs; chance level ~ K*K/870.
Usage (from python/): python real_replication.py --csv ../data/processed/X_losses.csv --start 1989-06-01 --end 1998-06-15 --boot 40       Outputs -> ../results/real_replication/
"""
import argparse, os
import numpy as np, pandas as pd
from rmlm.fast_lib import *
from consensus_order import mbb, nrm

def window_scores(Xw, B, rng):
    n, d = Xw.shape; ko, kA = int(.11 * n), int(.04 * n); e0, A0, g0 = pipeline(Xw, 1.3, 0.1, ko, kA, 0.1); coef = np.zeros((d, d))
    for (j, i) in e0: coef[j, i] = A0[i, j]
    fr = np.zeros((d, d)); fx = np.zeros((d, d))
    for _ in range(B):
        Xb = mbb(Xw, 20, rng); e, _, _ = pipeline(Xb, 1.3, 0.1, ko, kA, 0.1)
        for (j, i) in e: fr[j, i] += 1
        for (j, i) in hard_threshold_dag(nrm(algorithm2(to_frechet(Xb), g0, kA)), 0.1): fx[j, i] += 1
    return dict(coef=coef, freq=fr / B + 1e-3 * coef, fixedfreq=fx / B + 1e-3 * coef)
def topk(M, K, skel=False):
    d = len(M); 
    if skel: M = np.maximum(M, M.T); idx = [(i, j) for i in range(d) for j in range(i + 1, d)]
    else: idx = [(i, j) for i in range(d) for j in range(d) if i != j]
    v = np.array([M[i, j] for i, j in idx]); order = np.argsort(-v)[:K]; return {idx[o] for o in order}

def main():
    p = argparse.ArgumentParser(); p.add_argument("--csv", required=True); p.add_argument("--start"); p.add_argument("--end"); p.add_argument("--boot", type=int, default=40); p.add_argument("--out", default="../results/real_replication"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.csv, index_col=0, parse_dates=True).loc[a.start:a.end]; X = df.values.astype(float); n = len(X); S = 252; rng = np.random.default_rng(0); rows = []
    for L in (3, 5):
        W = L * S; sc = [window_scores(X[s:s + W], a.boot, rng) for s in range(0, n - W + 1, S)]
        for w in range(len(sc) - 1):
            for K in (20, 30):
                for k in ("coef", "freq", "fixedfreq"):
                    rows.append(dict(L=L, pair=w, K=K, method=k, overlap_dir=len(topk(sc[w][k], K) & topk(sc[w + 1][k], K)), overlap_skel=len(topk(sc[w][k], K, True) & topk(sc[w + 1][k], K, True))))
        print("done L", L, flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{a.out}/overlaps.csv", index=False); G = T.groupby(["L", "K", "method"]).agg(overlap_dir=("overlap_dir", "mean"), overlap_skel=("overlap_skel", "mean"), pairs=("pair", "count")).round(2); G.to_csv(f"{a.out}/summary.csv"); print(G.to_string())
    open(f"{a.out}/summary.txt", "w").write(f"top-K overlap between consecutive windows (B={a.boot}); chance level for K=20: ~0.5 directed, ~1 skeleton\n" + G.to_string())
if __name__ == "__main__":
    main()
