"""v61_equiv.py - permutation equivariance test. For 24 pool graphs (taken from the TEST blocks where possible) node labels of the data were randomly permuted (v61_perm.py) and features recomputed.
After undoing the permutation every feature and every model score is compared with its original value; the projection is compared on original vs permuted scores. Writes results/v61/equivariance/*.csv"""
import os, pickle, json
import numpy as np, pandas as pd
from v61_learn import *
OUTD = f"{R}/equivariance"; os.makedirs(OUTD, exist_ok=True)
def unperm(v, p, d):
    """v: values over ordered pairs (a,b) of the PERMUTED labelling (a holds old node p[a]); returns values on the ORIGINAL labelling flattened over ordered pairs."""
    Mp = to_mat(v, d); Mo = np.zeros((d, d)); Mo[np.ix_(p, p)] = Mp; return Mo[~np.eye(d, dtype=bool)]
pool = {g["name"]: g for g in load(["pool"])}; names = sorted(f[:-4] for f in os.listdir(f"{R}/perm")); sp = pickle.load(open(f"{R}/models/split0.pkl", "rb")); models, thr0, thr1, tau = sp["models"], sp["thr0"], sp["thr1"], sp["tau"]
frows, srows, prow, prow2 = [], [], [], []
for nm in names:
    g = pool[nm]; z = np.load(f"{R}/perm/{nm}.npz"); p = z["perm"]; d = g["d"]; Fp = np.stack([unperm(z["F"][:, k], p, d) for k in range(z["F"].shape[1])], 1); D = np.abs(Fp - g["F"])
    for k, f in enumerate(FEATS): frows.append(dict(graph=nm, feature=f, max_abs_diff=D[:, k].max(), frac_pairs_diff_gt_1e6=float((D[:, k] > 1e-6).mean()), max_rel=float((D[:, k] / (np.abs(g["F"][:, k]) + 1e-9)).max())))
    gp = dict(g); gp["F"] = Fp; sec = to_mat(g["F"][:, FI["margin_adj"]], d); secp = to_mat(Fp[:, FI["margin_adj"]], d)
    for m in ["FA_bag", "fixed_fusion", "LR", "MLP", "HGB", "MLP|no_ctx", "HGB|no_ctx"]:
        s0 = score(m, g, models) if m != "FA_bag_B40" else None; s1 = score(m, gp, models); dd = np.abs(s0 - s1)
        M0, M1 = to_mat(s0, d), to_mat(s1, d); E0 = greedy_dag2(M0, thr1[m], sec); E1 = greedy_dag2(M1, thr1[m], secp)
        # naive projection with index tie-breaking only (V6 behaviour) on the permuted vs original scores
        from v6_common import greedy_dag
        N0 = greedy_dag(M0, thr1[m]); N1 = greedy_dag(M1, thr1[m]); T = tset(g["y"], d)
        srows.append(dict(graph=nm, method=m, max_abs_score_diff=dd.max(), mean_abs_score_diff=dd.mean(), frac_pairs_diff_gt_1e3=float((dd > 1e-3).mean()), AP_orig=ap1(s0, g["y"]), AP_perm=ap1(s1, g["y"]),
                          proj_labelfree_tb_edges_changed=len(E0 ^ E1), proj_index_tb_edges_changed=len(N0 ^ N1), n_proj_edges=len(E0), F1_labelfree_orig=prf_shd(E0, T)[2], F1_labelfree_perm=prf_shd(E1, T)[2], F1_indextb_orig=prf_shd(N0, T)[2], F1_indextb_perm=prf_shd(N1, T)[2]))
    # projection tie-breaking ISOLATED: permute the (identical) score matrix itself, project, undo
    from v6_common import greedy_dag
    for m in ["FA_bag", "fixed_fusion", "LR", "MLP", "HGB"]:
        s0 = score(m, g, models); M0 = to_mat(s0, d); Mp = M0[np.ix_(p, p)]; secp2 = sec[np.ix_(p, p)]; back = lambda E: {(int(p[a]), int(p[b])) for (a, b) in E}
        i0 = greedy_dag(M0, thr1[m]); i1 = back(greedy_dag(Mp, thr1[m])); l0 = greedy_dag2(M0, thr1[m], sec); l1 = back(greedy_dag2(Mp, thr1[m], secp2)); tie = len(i0 ^ i1)
        prow2.append(dict(graph=nm, method=m, edges_changed_index_tiebreak=len(i0 ^ i1), edges_changed_labelfree_tiebreak=len(l0 ^ l1), n_edges=len(i0)))
    # exact ties in the frequency matrices (cause of index-dependent tie-breaking)
    f = g["F"][:, FI["freq_adj"]]; v, c = np.unique(f[f > 0], return_counts=True); prow.append(dict(graph=nm, frac_positive_pairs_in_tied_freq_values=float(c[c > 1].sum() / max(1, c.sum())), n_pos=int(c.sum())))
F = pd.DataFrame(frows); S = pd.DataFrame(srows); F.to_csv(f"{OUTD}/feature_equivariance_per_graph.csv", index=False); S.to_csv(f"{OUTD}/score_equivariance_per_graph.csv", index=False); pd.DataFrame(prow).to_csv(f"{OUTD}/tie_fraction.csv", index=False)
Fs = F.groupby("feature").agg(max_abs_diff=("max_abs_diff", "max"), frac_pairs_changed=("frac_pairs_diff_gt_1e6", "mean")).reset_index(); Fs.to_csv(f"{OUTD}/feature_equivariance_summary.csv", index=False)
Ss = S.groupby("method").agg(n_graphs=("graph", "nunique"), max_abs_score_diff=("max_abs_score_diff", "max"), mean_abs_score_diff=("mean_abs_score_diff", "mean"), frac_pairs_gt_1e3=("frac_pairs_diff_gt_1e3", "mean"), dAP=("AP_perm", "mean"), AP_orig=("AP_orig", "mean"),
                              proj_edges_changed_labelfree=("proj_labelfree_tb_edges_changed", "mean"), proj_edges_changed_index=("proj_index_tb_edges_changed", "mean"), n_proj_edges=("n_proj_edges", "mean"), F1_lf_o=("F1_labelfree_orig", "mean"), F1_lf_p=("F1_labelfree_perm", "mean"), F1_ix_o=("F1_indextb_orig", "mean"), F1_ix_p=("F1_indextb_perm", "mean")).reset_index()
Ss["dAP"] = Ss["dAP"] - Ss["AP_orig"]; Ss.to_csv(f"{OUTD}/score_equivariance_summary.csv", index=False)
pd.DataFrame(prow2).to_csv(f"{OUTD}/projection_tiebreak_isolated_per_graph.csv", index=False); PT = pd.DataFrame(prow2).groupby("method")[["edges_changed_index_tiebreak", "edges_changed_labelfree_tiebreak", "n_edges"]].mean().reset_index(); PT.to_csv(f"{OUTD}/projection_tiebreak_isolated_summary.csv", index=False); print(PT.round(3))
pd.set_option("display.width", 250); print(Fs.round(6).to_string()); print(Ss.round(4).to_string()); print(pd.DataFrame(prow).describe().round(3))
