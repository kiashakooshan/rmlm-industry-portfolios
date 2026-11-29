"""consensus_order.py - remedy for the order instability: CONSENSUS ORDER (bagged ordering).
Idea: the causal order from Algorithm 1 is the unstable step. Re-estimate it on B_in moving-block bootstrap resamples, average each node's generation
rank, sort -> one total order; then run Algorithm 2 + thresholding with that order (nodes in singleton generations).
Evaluation is NESTED: for each of B_out outer resamples the consensus order is rebuilt from B_in inner resamples of that outer sample, so the
reported stability is of the whole consensus procedure, not of one fixed order.
Schemes compared on the same outer resamples:  full (Phi re-run) | fixed (order of original data) | consensus (bagged order).
 --mode sim   : simulated max-linear data with known truth (order accuracy, F1, precision of stable edges)
 --mode real  : real data (stable edges, Kendall tau of the order across resamples, edge list)
Usage (from python/):
  python consensus_order.py --mode real --csv ../data/processed/X_losses.csv --start 1989-06-01 --end 1998-06-15 --bout 40 --bin 20
  python consensus_order.py --mode sim --reps 3 --bout 20 --bin 20
Outputs -> ../results/consensus_order/
"""
import argparse, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import kendalltau
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rmlm.fast_lib import *

def nrm(A): return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
def rank_of(groups, d):
    r = np.zeros(d)
    for g, nodes in enumerate(groups):
        for v in nodes: r[v] = g
    return r
def mbb(X, block, rng):
    n = len(X); st = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
    return np.concatenate([X[s:s + block] for s in st])[:n]
def consensus_rank(X, B_in, block, rng, ko):
    """mean generation rank over B_in resamples (+ the sample itself); returns mean-rank vector"""
    d = X.shape[1]; R = [rank_of(algorithm1(to_frechet(X), 1.3, 0.1, ko), d)]
    for _ in range(B_in): R.append(rank_of(algorithm1(to_frechet(mbb(X, block, rng)), 1.3, 0.1, ko), d))
    return np.mean(R, axis=0)
def groups_from_rank(m):
    return [[int(v)] for v in np.lexsort((np.arange(len(m)), m))]      # sources first, singleton generations
def edges_with_groups(X, groups, kA, delta):
    return hard_threshold_dag(nrm(algorithm2(to_frechet(X), groups, kA)), delta)

def one_outer(args):
    X, g0, groups_cons0, seed, B_in, block, ko, kA, delta = args
    rng = np.random.default_rng(seed); Xb = mbb(X, block, rng); d = X.shape[1]
    e_full, _, g = pipeline(Xb, 1.3, 0.1, ko, kA, delta)
    e_fix = edges_with_groups(Xb, g0, kA, delta)
    m = consensus_rank(Xb, B_in, block, rng, ko); e_con = edges_with_groups(Xb, groups_from_rank(m), kA, delta)
    return e_full, e_fix, e_con, rank_of(g, d), m

def run(X, B_out, B_in, block, delta, seed, procs):
    n, d = X.shape; ko, kA = int(.11 * n), int(.04 * n); rng = np.random.default_rng(seed)
    g0 = algorithm1(to_frechet(X), 1.3, 0.1, ko); m0 = consensus_rank(X, B_in, block, rng, ko); gc0 = groups_from_rank(m0)
    e_single = edges_with_groups(X, g0, kA, delta); e_cons = edges_with_groups(X, gc0, kA, delta)
    jobs = [(X, g0, gc0, int(rng.integers(1e9)), B_in, block, ko, kA, delta) for _ in range(B_out)]
    with Pool(procs) as P: res = P.map(one_outer, jobs)
    cnt = {k: {} for k in ("full", "fixed", "cons")}
    for r in res:
        for k, e in zip(("full", "fixed", "cons"), r[:3]):
            for x in e: cnt[k][x] = cnt[k].get(x, 0) + 1
    r0, rc = rank_of(g0, d), m0
    tau_full = np.nanmean([kendalltau(r[3], r0)[0] for r in res]); tau_cons = np.nanmean([kendalltau(r[4], rc)[0] for r in res])
    return dict(e_single=e_single, e_cons=e_cons, cnt=cnt, B=B_out, tau_full=tau_full, tau_cons=tau_cons, g0=g0, m0=m0, res=res)

def nstable(cnt, B, t): return sum(v / B >= t for v in cnt.values())

def main():
    p = argparse.ArgumentParser(); p.add_argument("--mode", required=True, choices=["sim", "real"]); p.add_argument("--csv"); p.add_argument("--start"); p.add_argument("--end")
    p.add_argument("--bout", type=int, default=30); p.add_argument("--bin", type=int, default=20); p.add_argument("--block", type=int, default=20)
    p.add_argument("--delta", type=float, default=0.1); p.add_argument("--reps", type=int, default=3); p.add_argument("--densities", type=float, nargs="*", default=[0.05, 0.1, 0.2])
    p.add_argument("--procs", type=int, default=os.cpu_count()); p.add_argument("--out", default="../results/consensus_order"); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.mode == "real":
        df = pd.read_csv(a.csv, index_col=0, parse_dates=True).loc[a.start:a.end]; names = list(df.columns); X = df.values.astype(float)
        R = run(X, a.bout, a.bin, a.block, a.delta, a.seed, a.procs); B = R["B"]; d = X.shape[1]
        out = open(f"{a.out}/summary_real.txt", "w")
        def say(s): print(s); out.write(s + "\n")
        say(f"real data n={len(X)}, B_out={a.bout}, B_in={a.bin}, block={a.block}, delta={a.delta}")
        say(f"edges: single run {len(R['e_single'])}, consensus-order run {len(R['e_cons'])}")
        for t in (.5, .7, .9): say(f"stable edges freq>={t}:  full {nstable(R['cnt']['full'],B,t)}  fixed {nstable(R['cnt']['fixed'],B,t)}  consensus {nstable(R['cnt']['cons'],B,t)}")
        say(f"mean Kendall tau of order across outer resamples: Algorithm 1 vs original {R['tau_full']:.3f}; consensus vs original consensus {R['tau_cons']:.3f}")
        mr = pd.Series(R["m0"], index=names).sort_values(); say("consensus order, first 8 (mean generation rank): " + ", ".join(f"{k} {v:.1f}" for k, v in mr.head(8).items()))
        rows = [dict(parent=names[j], child=names[i], freq_full=R["cnt"]["full"].get((j, i), 0) / B, freq_fixed=R["cnt"]["fixed"].get((j, i), 0) / B, freq_consensus=R["cnt"]["cons"].get((j, i), 0) / B) for (j, i) in set().union(*[set(c) for c in R["cnt"].values()])]
        T = pd.DataFrame(rows).sort_values("freq_consensus", ascending=False); T.to_csv(f"{a.out}/edge_freq_real.csv", index=False)
        say(T.head(15).round(2).to_string(index=False)); out.close()
        ts = np.linspace(.3, 1, 15); fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for k, lab, c in (("full", "Algorithm 1 re-run (full)", "#b45309"), ("fixed", "fixed order (of original data)", "#6b7280"), ("cons", "consensus order (nested)", "#14325c")):
            ax[0].plot(ts, [nstable(R["cnt"][k], B, t) for t in ts], label=lab, color=c)
        ax[0].set_yscale("symlog"); ax[0].set_xlabel("frequency threshold"); ax[0].set_ylabel("number of edges at or above threshold"); ax[0].legend(fontsize=8); ax[0].set_title("Edge stability, three ways of handling the order", fontsize=9)
        ax[1].bar(["Algorithm 1", "consensus"], [R["tau_full"], R["tau_cons"]], color=["#b45309", "#14325c"]); ax[1].set_ylabel("mean Kendall tau to original order"); ax[1].set_ylim(0, 1); ax[1].set_title("Order reproducibility across resamples", fontsize=9)
        plt.tight_layout(); plt.savefig(f"{a.out}/fig_consensus_real.png", dpi=200); plt.close(); return
    rows = []
    for dens in a.densities:
        for rep in range(a.reps):
            X, A, C = simulate_rmlm(30, 2285, dens, seed=100 * int(dens * 100) + rep); n, d = X.shape; truth = hard_threshold_dag(A, 0.0)
            anc = reach_edges(A); R = run(X, a.bout, a.bin, a.block, a.delta, a.seed + rep, a.procs); B = R["B"]
            def order_acc(rank): return np.mean([rank[j] < rank[i] for (j, i) in anc]) if anc else np.nan
            _, _, gs = pipeline(X, 1.3, 0.1, int(.11 * n), int(.04 * n), a.delta)
            row = dict(density=dens, rep=rep, true_edges=len(truth), order_acc_single=order_acc(rank_of(gs, d)), order_acc_cons=order_acc(R["m0"]))
            for lab, e in (("single", R["e_single"]), ("cons", R["e_cons"])):
                pr, rc = prec_rec(e, truth); row[f"prec_{lab}"], row[f"rec_{lab}"] = pr, rc
            for k in ("full", "fixed", "cons"):
                st = {x for x, v in R["cnt"][k].items() if v / B >= .7}; pr, rc = prec_rec(st, truth); row[f"stable_{k}"], row[f"stable_prec_{k}"], row[f"stable_rec_{k}"] = len(st), pr, rc
            row["tau_full"], row["tau_cons"] = R["tau_full"], R["tau_cons"]; rows.append(row); print(row, flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{a.out}/sim_results.csv", index=False)
    G = T.groupby("density").mean(numeric_only=True).drop(columns="rep"); G.to_csv(f"{a.out}/sim_summary.csv"); print(G.round(2).T.to_string())
    open(f"{a.out}/summary_sim.txt", "w").write(f"B_out={a.bout}, B_in={a.bin}, reps={a.reps}\n" + G.round(3).T.to_string())

if __name__ == "__main__":
    main()
