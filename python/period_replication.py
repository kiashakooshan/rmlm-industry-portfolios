"""period_replication.py - does the edge ranking of the ORIGINAL period (1989-06-01..1998-06-15, n=2285) reappear in later/earlier DISJOINT periods of the same length?
Periods are consecutive non-overlapping blocks of n=2285 trading days from the full CRSP file (value-weighted 30 industries): P0 (before), P1 original, P2..P5 after.
Scores per period: single-run coefficient, RMLM-Bag frequency (raw), FA-RMLM-Bag frequency (market factor removed). Metrics between every pair of periods: top-K overlap of directed edges and skeleton pairs (chance ~ K^2/870 and similar),
Spearman correlation of the full frequency matrices, and top-5 overlap of 'out-influence' (sum of out-frequencies).   Usage (from python/): python period_replication.py --B 60     Outputs -> ../results/period_replication/
"""
import argparse, os, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from rmlm.fast_lib import *
from rmlm.data_prep import load_raw
from method_sweep import freq_matrix, mk_pipe
from factor_robust import resid_losses
from real_replication import topk

def main():
    p = argparse.ArgumentParser(); p.add_argument("--B", type=int, default=60); p.add_argument("--out", default="../results/period_replication"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = load_raw().dropna(); n = 2285; i0 = df.index.get_loc(pd.Timestamp("1989-06-01")); starts = [i0 - n] + [i0 + k * n for k in range(5)]; names = ["P0", "P1(orig)", "P2", "P3", "P4", "P5"]; S = {}
    for nm, s in zip(names, starts):
        if s < 0 or s + n > len(df): continue
        w = df.iloc[s:s + n]; X = np.maximum(-w.values.astype(float) / 100.0, 0.0); print(nm, w.index[0].date(), w.index[-1].date(), flush=True)
        rng = np.random.default_rng(1); ko, kA = int(.11 * n), int(.04 * n); e0, A0, _ = pipeline(X, 1.3, 0.1, ko, kA, 0.1); C = np.zeros((30, 30))
        for (j, i) in e0: C[j, i] = A0[i, j]
        S[nm] = dict(span=f"{w.index[0].date()}..{w.index[-1].date()}", coef=C, bag=freq_matrix(X, a.B, rng, mk_pipe(.11, .04, .1)) + 1e-3 * C, fa=freq_matrix(resid_losses(X), a.B, rng, mk_pipe(.11, .04, .1)))
        print("  done", flush=True)
    cols = list(df.columns); rows = []
    for (u, v) in itertools.combinations(S, 2):
        for m in ("coef", "bag", "fa"):
            Mu, Mv = S[u][m], S[v][m]; off = ~np.eye(30, dtype=bool); r = dict(A=u, B=v, method=m)
            for K in (20, 30): r[f"dir@{K}"] = len(topk(Mu, K) & topk(Mv, K)); r[f"skel@{K}"] = len(topk(Mu, K, True) & topk(Mv, K, True))
            r["spearman"] = spearmanr(Mu[off], Mv[off])[0]; ou, ov = Mu.sum(1), Mv.sum(1); r["src_top5"] = len(set(np.argsort(-ou)[:5]) & set(np.argsort(-ov)[:5])); rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(f"{a.out}/pairs.csv", index=False); G = T.groupby("method").mean(numeric_only=True).round(3); G.to_csv(f"{a.out}/summary.csv")
    pd.DataFrame({nm: S[nm]["span"] for nm in S}, index=["span"]).T.to_csv(f"{a.out}/periods.csv")
    for nm in S:
        for m in ("bag", "fa"): pd.DataFrame(S[nm][m], index=cols, columns=cols).round(3).to_csv(f"{a.out}/freq_{nm.split('(')[0]}_{m}.csv")
    txt = "chance: dir@20=%.2f dir@30=%.2f skel@20=%.2f skel@30=%.2f src_top5=%.2f\n" % (20*20/870, 30*30/870, 20*20/435, 30*30/435, 25/30) + G.to_string(); open(f"{a.out}/summary.txt", "w").write(txt); print(txt); print(T[T.method.isin(['bag','fa'])].to_string())
if __name__ == "__main__":
    main()
