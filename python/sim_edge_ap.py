"""sim_edge_ap.py - does stability selection + consensus order give a better EDGE ranking than the single run? (simulation, truth known)
Scores for every ordered pair (j->i): single run (0/1); selection frequency under the full bootstrap (order re-estimated); fixed order; consensus order (nested).
Metrics: average precision (AP) of the score against the true minimum DAG, directed and skeleton; precision/recall/F1 of the sets at frequency >= 0.7 and >= 0.5.
Settings: model true (density 0.05/0.1/0.2) and model violated by an additive common factor (c=2, density 0.1).
Usage (from python/): python sim_edge_ap.py --reps 4 --bout 30 --bin 15      Outputs -> ../results/sim_edge_ap/
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from rmlm.fast_lib import *
from consensus_order import run
from extra_experiments import sim_hidden_add

def scores(cnt, B, d, items=None):
    M = np.zeros((d, d))
    for (j, i), v in cnt.items(): M[j, i] = v / B
    return M
def evaluate(M, truth_set, d):
    T = np.zeros((d, d)); 
    for (j, i) in truth_set: T[j, i] = 1
    off = ~np.eye(d, dtype=bool); ap = average_precision_score(T[off], M[off])
    Sk = np.maximum(M, M.T); Tk = np.maximum(T, T.T); iu = np.triu_indices(d, 1); apk = average_precision_score(Tk[iu], Sk[iu]); return ap, apk
def pr(est, truth):
    p, r = prec_rec(est, truth); f = 2 * p * r / (p + r) if p + r > 0 else 0.0; return p, r, f

def main():
    p = argparse.ArgumentParser(); p.add_argument("--reps", type=int, default=4); p.add_argument("--bout", type=int, default=30); p.add_argument("--bin", type=int, default=15); p.add_argument("--out", default="../results/sim_edge_ap"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = []; d, n = 30, 2285
    settings = [("model true", 0.05, 0), ("model true", 0.1, 0), ("model true", 0.2, 0), ("additive factor c=2", 0.1, 2.0)]
    for lab, dens, c in settings:
        for rep in range(a.reps):
            seed = 700 + 10 * rep + int(dens * 100)
            if c == 0: X, A, _ = simulate_rmlm(d, n, dens, seed=seed)
            else: X, A, _ = sim_hidden_add(d, n, dens, c, seed)
            truth = hard_threshold_dag(A, 0.0); R = run(X, a.bout, a.bin, 20, 0.1, rep, os.cpu_count()); B = R["B"]
            sc = {"single": scores({e: B for e in R["e_single"]}, B, d), "full": scores(R["cnt"]["full"], B, d), "fixed": scores(R["cnt"]["fixed"], B, d), "consensus": scores(R["cnt"]["cons"], B, d)}
            for k, M in sc.items():
                ap, apk = evaluate(M, truth, d); row = dict(setting=lab, density=dens, rep=rep, method=k, AP_directed=ap, AP_skeleton=apk)
                for t in (0.7, 0.5):
                    est = {(j, i) for j in range(d) for i in range(d) if M[j, i] >= t}; p_, r_, f_ = pr(est, truth); row.update({f"prec@{t}": p_, f"rec@{t}": r_, f"F1@{t}": f_, f"size@{t}": len(est)})
                rows.append(row)
            print(lab, dens, rep, {r["method"]: round(r["AP_directed"], 3) for r in rows[-4:]}, flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{a.out}/sim_edge_ap.csv", index=False)
    G = T.groupby(["setting", "density", "method"]).mean(numeric_only=True).drop(columns="rep").round(3); G.to_csv(f"{a.out}/summary.csv"); print(G[["AP_directed", "AP_skeleton", "prec@0.7", "rec@0.7", "F1@0.7", "F1@0.5"]].to_string())
    open(f"{a.out}/summary.txt", "w").write(f"reps={a.reps}, B_out={a.bout}, B_in={a.bin}, d=30, n=2285\n" + G[["AP_directed", "AP_skeleton", "prec@0.7", "rec@0.7", "F1@0.7", "F1@0.5", "size@0.7"]].to_string())
if __name__ == "__main__":
    main()
