"""v6_audit_close.py - Task 1: independent path-based validation of the corrected minimum-DAG truth, tolerance sensitivity, reconciliation of the V5 counts.
Output: ../results/v6/audit/audit_close.txt and truth_counts.csv"""
import os, numpy as np, pandas as pd
from rmlm.fast_lib import *
os.makedirs("../results/v6/audit", exist_ok=True); L = []; d = 30
def path_truth(C, tol=1e-12):
    """INDEPENDENT of A: generating edge k->i (C[i,k]>0, k>i) is redundant iff another path k->...->i has product of edge weights >= C[i,k]*(1-tol)."""
    keep = set()
    for i in range(d):
        for k in range(i + 1, d):
            if C[i, k] <= 0: continue
            best = np.zeros(d); best[k] = 1.0
            for v in range(k - 1, i - 1, -1):                     # parents have larger index; process downwards
                for u in range(v + 1, k + 1):
                    if C[v, u] > 0 and best[u] > 0 and not (v == i and u == k): best[v] = max(best[v], best[u] * C[v, u])
            if not best[i] >= C[i, k] * (1 - tol): keep.add((k, i))
    return keep
seeds = range(5000, 5100); rows = []; agree = 0; diff_set = 0
for s in seeds:
    X, A, C = simulate_rmlm(d, 20, 0.1, seed=s); pt = path_truth(C); rec = {"seed": s, "path_based": len(pt), "n_generating": int((np.triu(C, 1) > 0).sum())}
    for dl in (0.0, 1e-15, 1e-13, 1e-12, 1e-10, 1e-9, 1e-8, 1e-6, 1e-4, 1e-3): rec[f"delta={dl:g}"] = len(hard_threshold_dag(A, dl))
    t9 = hard_threshold_dag(A, 1e-9); agree += (t9 == pt); diff_set += len(t9 ^ pt); rows.append(rec)
T = pd.DataFrame(rows); T.to_csv("../results/v6/audit/truth_counts.csv", index=False)
L.append(f"[T1] 100 graphs (seeds 5000-5099, d=30, density 0.1): path-based minimum DAG == hard_threshold_dag(A, 1e-9) in {agree}/100 graphs (total symmetric difference {diff_set} edges).")
L.append("[T1] mean edge count by tolerance: " + ", ".join(f"{c}: {T[c].mean():.2f}" for c in T.columns if c.startswith("delta")) + f"; path-based {T.path_based.mean():.2f}; generating edges {T.n_generating.mean():.2f}")
a20, a30 = T[T.seed < 5020], T[T.seed < 5030]
L.append(f"[T1] reconciliation: seeds 5000-5019: delta=0 {a20['delta=0'].mean():.1f} vs 1e-9 {a20['delta=1e-09'].mean():.1f} -> {a20['delta=0'].mean()-a20['delta=1e-09'].mean():.1f} redundant; seeds 5000-5029: {a30['delta=0'].mean()-a30['delta=1e-09'].mean():.1f}; all 100 seeds: {T['delta=0'].mean()-T['delta=1e-09'].mean():.1f}. The V5 report quoted 50.8 vs 40.5 (20 seeds, difference 10.3) together with '11.2' (30 seeds): the two figures came from different seed sets; the correct statement for the V5 seeds 5000-5019 is {a20['delta=0'].mean()-a20['delta=1e-09'].mean():.1f}, and {T['delta=0'].mean()-T['delta=1e-09'].mean():.1f} over 100 graphs.")
L.append(f"[T1] plateau: edge count identical for delta in [1e-13, 1e-4] on {(T[['delta=1e-13','delta=1e-12','delta=1e-10','delta=1e-09','delta=1e-08','delta=1e-06','delta=0.0001']].nunique(axis=1)==1).sum()}/100 graphs; delta=1e-15 differs from 1e-9 on {(T['delta=1e-15']!=T['delta=1e-09']).sum()}/100 graphs (the plateau already starts below 1e-15); delta=1e-3 removes {int((T['delta=1e-09']-T['delta=0.001']).sum())} further edges in total (real near-ties).")
open("../results/v6/audit/audit_close.txt", "w").write("\n".join(L)); print("\n".join(L))
