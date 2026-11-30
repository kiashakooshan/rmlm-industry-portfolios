"""extra_experiments.py - three quick experiments that sharpen the method.
 e1: hidden common factor in simulation. X_i = max( (A x_max Z)_i , c*u_i*M ) with M a hidden Frechet(2) source loading on every node.
     Does Algorithm 1 invent sources / wrong order? Is the estimated source-ness related to the loading u_i? Does the fit test T reject?
 e2: asymptotic dependence of the estimated edges. Ledford-Tawn eta (Hill estimator on min of the two Pareto-transformed margins);
     eta=1 asymptotic dependence (what the RMLM implies for connected pairs), eta<1 asymptotic independence. Block-bootstrap CI.
 e3: stable functionals. Implied tail dependence chi_ij = sum_k min(a_ik^2, a_jk^2) and out-influence O_j = sum_{i!=j} a_ij^2, versus edges and order:
     reproducibility over block-bootstrap resamples (real data) and error against the truth (simulation).
Usage (from python/):  python extra_experiments.py --exp e1|e2|e3|all --csv ../data/processed/X_losses.csv --start 1989-06-01 --end 1998-06-15
Outputs -> ../results/extra/
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr, rankdata
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rmlm.fast_lib import *
import experiments_all as E
OUT = "../results/extra"

def nrm(A): return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
def rank_of(groups, d):
    r = np.zeros(d)
    for g, nodes in enumerate(groups):
        for v in nodes: r[v] = g
    return r
def mbb(X, block, rng):
    n = len(X); st = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
    return np.concatenate([X[s:s + block] for s in st])[:n]
def frechet(rng, size): return (-np.log(rng.uniform(size=size))) ** (-0.5)
def chi_from_A(A):
    A2 = A ** 2; d = len(A); return np.array([[np.minimum(A2[i], A2[j]).sum() for j in range(d)] for i in range(d)])
def out_influence(A): A2 = A ** 2; np.fill_diagonal(A2, 0); return A2.sum(axis=0)

def sim_hidden(d, n, dens, c, seed):
    rng = np.random.default_rng(seed); _, A, _ = simulate_rmlm(d, n, dens, seed=seed)
    Z = frechet(rng, (n, d)); X0 = (Z[:, None, :] * A[None]).max(axis=2); u = rng.uniform(0.3, 1.0, d); M = frechet(rng, n)
    return np.maximum(X0, c * u[None] * M[:, None]), A, u

def e1(args):
    rows = []; d, n = 30, 2285; ko, kA = int(.11 * n), int(.04 * n)
    for c in (0, 0.5, 1.0, 2.0):
        for rep in range(5):
            X, A, u = sim_hidden(d, n, 0.1, c, 1000 + rep); truth = hard_threshold_dag(A, 0.0); anc = reach_edges(A)
            e, _, g = pipeline(X, 1.3, 0.1, ko, kA, 0.1); r = rank_of(g, d); pr, rc = prec_rec(e, truth)
            true_src = [i for i in range(d) if not any(A[i, j] > 0 and j != i for j in range(d)) ] if False else [j for j in range(d) if not any(A[j, k] > 0 and k != j for k in range(d))]
            oa = np.mean([r[j] < r[i] for (j, i) in anc]); frac_src = np.mean([r[j] == 0 for j in true_src]) if true_src else np.nan
            T, mu, q95 = (lambda Xs: (E.gof_stat(Xs, q=.95), None, None))(X)
            Xf = to_frechet(X); Ah = nrm(algorithm2(Xf, g, kA)); ref = [E.gof_stat(sample_from_A(Ah, n, np.random.default_rng(s)), q=.95, seed=s) for s in range(15)]
            rows.append(dict(c=c, rep=rep, order_acc=oa, true_sources_found_gen0=frac_src, n_gen0=int((r == 0).sum()), n_true_src=len(true_src), prec=pr, rec=rc, edges=len(e),
                             spearman_gen_vs_loading=spearmanr(r, u)[0] if c > 0 else np.nan, fit_T=T, fit_q95=float(np.quantile(ref, .95)), fit_rejected=T > np.quantile(ref, .95)))
            print(rows[-1], flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{OUT}/e1_hidden_factor.csv", index=False); G = T.groupby("c").mean(numeric_only=True).drop(columns="rep"); G.to_csv(f"{OUT}/e1_summary.csv")
    print(G.round(2).T.to_string()); open(f"{OUT}/e1_summary.txt", "w").write("5 replications per setting, d=30, n=2285, density 0.1\n" + G.round(3).T.to_string())

def hill_eta(Ui, Uj, kh):
    T = np.minimum(1 / (1 - Ui), 1 / (1 - Uj)); T = np.sort(T)[::-1]; return float(np.mean(np.log(T[:kh] / T[kh])))
def pobs(X): return rankdata(X, axis=0) / (len(X) + 1.0)
def e2(args, X, names):
    n, d = X.shape; kh = int(0.05 * n); ko, kA = int(.11 * n), int(.04 * n); e, A, g = pipeline(X, 1.3, 0.1, ko, kA, 0.1); rng = np.random.default_rng(0)
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]; U = pobs(X); eta0 = {p: hill_eta(U[:, p[0]], U[:, p[1]], kh) for p in pairs}
    B = args.boot; boots = {p: [] for p in pairs}
    for _ in range(B):
        Ub = pobs(mbb(X, 20, rng))
        for p in pairs: boots[p].append(hill_eta(Ub[:, p[0]], Ub[:, p[1]], kh))
    rows = []
    for p in pairs:
        lo, hi = np.quantile(boots[p], [.025, .975]); isedge = ((p[0], p[1]) in e) or ((p[1], p[0]) in e)
        rows.append(dict(a=names[p[0]], b=names[p[1]], eta=eta0[p], eta_lo=lo, eta_hi=hi, is_edge=isedge, asym_indep=hi < 1.0))
    T = pd.DataFrame(rows); T.to_csv(f"{OUT}/e2_eta_pairs.csv", index=False); Ed = T[T.is_edge]
    say = []; say.append(f"n={n}, Hill k_h={kh} (5% of n), block bootstrap B={B}; single-run edges: {len(e)} directed, {len(Ed)} distinct adjacent pairs")
    say.append(f"all {len(T)} pairs: median eta {T.eta.median():.3f}; share with upper 95% limit < 1 (asymptotic independence): {T.asym_indep.mean():.2f}")
    say.append(f"edge pairs: median eta {Ed.eta.median():.3f}; share with upper limit < 1: {Ed.asym_indep.mean():.2f} ({int(Ed.asym_indep.sum())} of {len(Ed)})")
    say.append(f"non-edge pairs: median eta {T[~T.is_edge].eta.median():.3f}; share asymptotically independent: {T[~T.is_edge].asym_indep.mean():.2f}")
    say.append("note: Hill-type eta is biased upward/downward depending on k_h; eta=1 does not mean proven dependence. Descriptive.")
    print("\n".join(say)); open(f"{OUT}/e2_summary.txt", "w").write("\n".join(say) + "\n")
    fig, ax = plt.subplots(figsize=(5.4, 3.8)); ax.hist(T[~T.is_edge].eta, bins=25, alpha=.6, label="non-edge pairs", color="#9ca3af"); ax.hist(Ed.eta, bins=25, alpha=.7, label="edge pairs", color="#14325c"); ax.axvline(1, c="k", lw=.8, ls="--")
    ax.set_xlabel("estimated eta (1 = asymptotic dependence)"); ax.set_ylabel("pairs"); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT}/fig_e2_eta.png", dpi=200)

def e3(args, X, names):
    n, d = X.shape; ko, kA = int(.11 * n), int(.04 * n); rng = np.random.default_rng(0); B = args.boot
    e0, A0, g0 = pipeline(X, 1.3, 0.1, ko, kA, 0.1); chi0 = chi_from_A(A0); iu = np.triu_indices(d, 1); O0 = out_influence(A0); r0 = rank_of(g0, d)
    res = dict(chi=[], A2=[], O=[], Orank=[], order=[], edge_j=[]); E0 = np.zeros((d, d)); 
    for (j, i) in e0: E0[i, j] = 1
    Eall = np.zeros((B, d, d))
    for b in range(B):
        Xb = mbb(X, 20, rng); e, A, g = pipeline(Xb, 1.3, 0.1, ko, kA, 0.1); chi = chi_from_A(A); O = out_influence(A); A2 = A ** 2; np.fill_diagonal(A2, 0)
        res["chi"].append(np.corrcoef(chi[iu], chi0[iu])[0, 1]); res["A2"].append(np.corrcoef(A2.ravel(), (A0 ** 2 - np.diag(np.diag(A0 ** 2))).ravel())[0, 1])
        res["O"].append(np.corrcoef(O, O0)[0, 1]); res["Orank"].append(kendalltau(O, O0)[0]); res["order"].append(kendalltau(rank_of(g, d), r0)[0])
        for (j, i) in e: Eall[b, i, j] = 1
        res["edge_j"].append(np.corrcoef(Eall[b].ravel(), E0.ravel())[0, 1])
    # data-based chi (empirical, model free) for reference
    Ue = pobs(X); q = .95; chi_emp = np.array([[np.mean((Ue[:, i] > q) & (Ue[:, j] > q)) / (1 - q) for j in range(d)] for i in range(d)])
    cm = {k: float(np.nanmean(v)) for k, v in res.items()}
    say = [f"real data, B={B} block bootstrap resamples of the full pipeline (single reference graph {len(e0)} edges)",
           f"mean correlation with the original-sample quantity, over resamples:",
           f"  implied tail dependence chi_ij (435 pairs):       {cm['chi']:.3f}",
           f"  squared coefficients a_ij^2 (870 entries):         {cm['A2']:.3f}",
           f"  edge indicators (870 entries):                     {cm['edge_j']:.3f}",
           f"  out-influence O_j = sum_i a_ij^2 (30 nodes):       Pearson {cm['O']:.3f}, Kendall rank {cm['Orank']:.3f}",
           f"  causal order (generation ranks), Kendall:          {cm['order']:.3f}",
           f"correlation between model-implied chi (original sample) and empirical chi(q=.95): {np.corrcoef(chi0[iu], chi_emp[iu])[0,1]:.3f}"]
    top = pd.Series(O0, index=names).sort_values(ascending=False).head(8)
    say.append("top out-influence nodes (original sample): " + ", ".join(f"{k} {v:.2f}" for k, v in top.items()))
    Os = np.array([out_influence(pipeline(mbb(X, 20, np.random.default_rng(100 + b)), 1.3, 0.1, ko, kA, 0.1)[1]) for b in range(40)])
    freq = {names[j]: float(np.mean([j in set(np.argsort(-Os[b])[:5]) for b in range(40)])) for j in range(d)}
    say.append("share of 40 resamples in which the node is in the top-5 out-influence: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(freq.items(), key=lambda x: -x[1])[:8]))
    print("\n".join(say)); open(f"{OUT}/e3_real_summary.txt", "w").write("\n".join(say) + "\n")
    # simulation: error against truth
    rows = []
    for dens in (0.05, 0.1, 0.2):
        for rep in range(3):
            Xs, As, _ = simulate_rmlm(30, 2285, dens, seed=100 * int(dens * 100) + rep); chiT = chi_from_A(As); OT = out_influence(As); truth = hard_threshold_dag(As, 0.0)
            ch, ed, oc, ordc = [], [], [], []; r_ = np.random.default_rng(rep); _, _, gs = pipeline(Xs, 1.3, 0.1, ko, kA, 0.1); rT = rank_of(gs, 30)
            for b in range(15):
                Xb = mbb(Xs, 20, r_); e, A, g = pipeline(Xb, 1.3, 0.1, ko, kA, 0.1); ch.append(np.corrcoef(chi_from_A(A)[iu], chiT[iu])[0, 1]); oc.append(np.corrcoef(out_influence(A), OT)[0, 1])
                ed.append(prec_rec(e, truth)[0])
            rows.append(dict(density=dens, rep=rep, corr_chi_truth=np.mean(ch), corr_O_truth=np.mean(oc), edge_precision=np.mean(ed)))
    S = pd.DataFrame(rows).groupby("density").mean(numeric_only=True).drop(columns="rep"); S.to_csv(f"{OUT}/e3_sim_summary.csv"); print(S.round(3).to_string())
    open(f"{OUT}/e3_sim_summary.txt", "w").write("simulation, 3 reps x 15 bootstrap resamples per density; mean correlation of the bootstrap estimate with the TRUE quantity\n" + S.round(3).to_string())
    labs = ["chi_ij", "a_ij^2", "edges", "O_j (Pearson)", "O_j (Kendall)", "order (Kendall)"]; vals = [cm["chi"], cm["A2"], cm["edge_j"], cm["O"], cm["Orank"], cm["order"]]
    fig, ax = plt.subplots(figsize=(6, 3.4)); ax.barh(labs[::-1], vals[::-1], color=["#b45309", "#b45309", "#9ca3af", "#14325c", "#14325c", "#14325c"][::-1]); ax.set_xlim(0, 1); ax.set_xlabel("mean correlation with original-sample value over bootstrap resamples"); plt.tight_layout(); plt.savefig(f"{OUT}/fig_e3_reproducibility.png", dpi=200)


def sim_hidden_add(d, n, dens, c, seed):
    """additive common factor: X_i = (A x_max Z)_i + c*u_i*M  (heavy-tailed factor added to every node)"""
    rng = np.random.default_rng(seed); _, A, _ = simulate_rmlm(d, n, dens, seed=seed)
    Z = frechet(rng, (n, d)); X0 = (Z[:, None, :] * A[None]).max(axis=2); u = rng.uniform(0.3, 1.0, d); M = frechet(rng, n)
    return X0 + c * u[None] * M[:, None], A, u

def e1b(args):
    """same as e1 but with an ADDITIVE common factor, plus precision/recall of the estimated source set (generation 0); also eta control on edge pairs"""
    rows = []; d, n = 30, 2285; ko, kA = int(.11 * n), int(.04 * n)
    for mode, fn in (("max-factor", sim_hidden), ("additive factor", sim_hidden_add)):
        for c in (0, 0.5, 1.0, 2.0, 4.0):
            for rep in range(5):
                X, A, u = fn(d, n, 0.1, c, 1000 + rep); truth = hard_threshold_dag(A, 0.0); anc = reach_edges(A)
                e, _, g = pipeline(X, 1.3, 0.1, ko, kA, 0.1); r = rank_of(g, d); pr, rc = prec_rec(e, truth)
                true_src = {j for j in range(d) if not any(A[j, k] > 0 and k != j for k in range(d))}; g0 = {int(v) for v in np.where(r == 0)[0]}
                Xf = to_frechet(X); Ah = nrm(algorithm2(Xf, g, kA)); ref = [E.gof_stat(sample_from_A(Ah, n, np.random.default_rng(s)), q=.95, seed=s) for s in range(15)]; T = E.gof_stat(X, q=.95)
                rows.append(dict(mode=mode, c=c, rep=rep, order_acc=np.mean([r[j] < r[i] for (j, i) in anc]), gen0_size=len(g0), gen0_precision=len(g0 & true_src) / max(len(g0), 1), true_src=len(true_src),
                                 src_recall=len(g0 & true_src) / max(len(true_src), 1), spearman_gen_loading=spearmanr(r, u)[0] if c > 0 else np.nan, edge_prec=pr, edge_rec=rc, fit_rejected=T > np.quantile(ref, .95)))
    T_ = pd.DataFrame(rows); T_.to_csv(f"{OUT}/e1b_factor_modes.csv", index=False); G = T_.groupby(["mode", "c"]).mean(numeric_only=True).drop(columns="rep"); G.to_csv(f"{OUT}/e1b_summary.csv")
    print(G.round(2).to_string()); open(f"{OUT}/e1b_summary.txt", "w").write("5 replications per setting, d=30, n=2285, density 0.1\n" + G.round(3).to_string())
    # eta control: truly asymptotically dependent (max-linear) data, same d, n, same estimator
    sh = []
    for rep in range(3):
        X, A, _ = simulate_rmlm(d, n, 0.1, seed=500 + rep); U = pobs(X); rng = np.random.default_rng(rep); kh = int(.05 * n); truth = hard_threshold_dag(A, 0.0); chi = chi_from_A(A)
        ep = {(min(j, i), max(j, i)) for (j, i) in truth}; B = 60; bt = {p: [] for p in ep}
        for _ in range(B):
            Ub = pobs(mbb(X, 20, rng))
            for p in ep: bt[p].append(hill_eta(Ub[:, p[0]], Ub[:, p[1]], kh))
        sh.append(np.mean([np.quantile(bt[p], .975) < 1 for p in ep]))
    msg = f"eta control on max-linear simulated data (edges are truly asymptotically dependent): share of true-edge pairs with upper 95% limit < 1: {np.mean(sh):.2f} (per rep {np.round(sh,2)})"
    print(msg); open(f"{OUT}/e2_control.txt", "w").write(msg + "\n")

def main():
    p = argparse.ArgumentParser(); p.add_argument("--exp", default="all"); p.add_argument("--csv"); p.add_argument("--start"); p.add_argument("--end"); p.add_argument("--boot", type=int, default=100)
    a = p.parse_args(); os.makedirs(OUT, exist_ok=True)
    if a.exp in ("e1", "all"): e1(a)
    if a.exp in ("e1b", "all"): e1b(a)
    if a.exp in ("e2", "e3", "all"):
        df = pd.read_csv(a.csv, index_col=0, parse_dates=True).loc[a.start:a.end]; names = list(df.columns); X = df.values.astype(float)
        if a.exp in ("e2", "all"): e2(a, X, names)
        if a.exp in ("e3", "all"): e3(a, X, names)
if __name__ == "__main__":
    main()
