"""v6_learn.py - Tasks 2-4: supervised edge-reliability learning on OBSERVABLE features (graph-level split), symbolic greedy-DAG projection, and unseen-SEM generalization.
Selection discipline: hyperparameters by mean per-graph directed AP on VAL graphs; thresholds (for P/R/F1/SHD) by mean per-graph F1 on VAL graphs, chosen separately for each method and for each method+projection. Test graphs are touched only for reporting.
Usage: python v6_learn.py   (needs results/v6/features/g*.npz from v6_features.py)"""
import os, glob, time, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from v6_common import *
from v6_features import SPLITS, FEATS, features
from v5_sem import sim_sem
warnings.filterwarnings("ignore"); d = 30; OFF = ~np.eye(d, dtype=bool); OUT = "../results/v6/learn"; os.makedirs(OUT, exist_ok=True); FI = {f: k for k, f in enumerate(FEATS)}

def load(split):
    G = []
    for gid in SPLITS[split]:
        z = np.load(f"../results/v6/features/g{gid}.npz", allow_pickle=True); m = z["meta"]; G.append(dict(gid=gid, F=z["F"], y=z["y"], ya=z["y_anc"], structure=m[0], density=float(m[1]), c=float(m[2]), feat_runtime=float(z["runtime"])))
    return G
def to_mat(v):
    M = np.zeros((d, d)); M[OFF] = v; return M
def truth_set(y):
    return {(j, i) for j, i in zip(*np.where(to_mat(y.astype(float)) > 0))}
def fused(F):                                       # fixed a-priori weights, no tuning: 0.5 adj-freq + 0.25 raw-freq + 0.25 adj-margin (per-graph max-normalised)
    mg = F[:, FI["margin_adj"]]; mg = mg / (mg.max() + 1e-12); return 0.5 * F[:, FI["freq_adj"]] + 0.25 * F[:, FI["freq_raw"]] + 0.25 * mg
def ece(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for k in range(bins):
        m = b == k
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e
def ap1(s, y):  # LEGACY tie handling (stable argsort breaks ties by index); archived V6 results only. New code: v62_metrics.average_precision
    if not y.any(): return np.nan
    o = np.argsort(-s, kind="stable"); yy = y[o]; tp = np.cumsum(yy); return float((tp[yy] / (np.arange(len(yy))[yy] + 1)).mean())
def graph_ap(S, G, key="y"):
    return float(np.nanmean([ap1(s, g[key]) for s, g in zip(S, G)]))
def stack(G):
    return np.vstack([g["F"] for g in G]), np.concatenate([g["y"] for g in G])
GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)
def pick_thr(S, G, proj):
    best, bt = -1, 0.5
    for t in GRID:
        f = np.mean([prf_shd(greedy_dag(to_mat(s), t) if proj else edge_set(to_mat(s), t), truth_set(g["y"]))[2] for s, g in zip(S, G)])
        if f > best: best, bt = f, t
    return float(bt)
def scale01(S_tr, S_all):                            # scores of non-probability methods (fusion) are already in [0,1]
    return S_all

def fit_models(Gtr, Gva):
    Xtr, ytr = stack(Gtr); models = {}; log = []; rng = np.random.default_rng(0)
    grids = {"LR": [dict(C=c) for c in (0.01, 0.1, 1, 10)], "MLP": [dict(h=h, a=a) for h in ((16,), (32, 16)) for a in (1e-3, 1e-1)], "HGB": [dict(depth=dp, it=it) for dp in (2, 3) for it in (100, 200)]}
    def build(name, hp):
        if name == "LR": return make_pipeline(StandardScaler(), LogisticRegression(C=hp["C"], max_iter=2000))
        if name == "MLP": return make_pipeline(StandardScaler(), MLPClassifier(hp["h"], alpha=hp["a"], max_iter=300, early_stopping=True, random_state=0))
        return HistGradientBoostingClassifier(max_depth=hp["depth"], max_iter=hp["it"], learning_rate=0.05, l2_regularization=1.0, random_state=0)
    for name, hps in grids.items():
        best = None
        for hp in hps:
            t0 = time.time(); m = build(name, hp).fit(Xtr, ytr); tt = time.time() - t0; ap = graph_ap([m.predict_proba(g["F"])[:, 1] for g in Gva], Gva); log.append(dict(model=name, hp=json.dumps(hp, default=str), val_AP=ap, train_s=tt))
            if best is None or ap > best[0]: best = (ap, hp, m, tt)
        models[name] = dict(model=best[2], hp=best[1], train_s=best[3])
    m = build("LR", dict(C=1)).fit(Xtr, rng.permutation(ytr)); models["LR_shuffled_labels"] = dict(model=m, hp=dict(C=1), train_s=0)      # negative control
    keep = [k for k, f in enumerate(FEATS) if not f.startswith("g_")]; m = build("HGB", models["HGB"]["hp"]).fit(Xtr[:, keep], ytr); models["HGB_no_graph_diag"] = dict(model=m, hp=models["HGB"]["hp"], train_s=0, cols=keep)
    keep2 = [k for k, f in enumerate(FEATS) if f in ("freq_raw", "rev_raw", "margin_raw", "coef_raw", "ostab_raw", "chi", "rho", "tc_raw")]; m = build("HGB", models["HGB"]["hp"]).fit(Xtr[:, keep2], ytr); models["HGB_raw_features_only"] = dict(model=m, hp=models["HGB"]["hp"], train_s=0, cols=keep2)   # no adjusted-data features
    return models, pd.DataFrame(log)
def scores(name, models, F):
    if name == "raw_bag": return F[:, FI["freq_raw"]]
    if name == "FA_bag": return F[:, FI["freq_adj"]]
    if name == "fixed_fusion": return fused(F)
    mm = models[name]; X = F[:, mm["cols"]] if "cols" in mm else F; return mm["model"].predict_proba(X)[:, 1]
METHODS = ["raw_bag", "FA_bag", "fixed_fusion", "LR", "MLP", "HGB", "HGB_no_graph_diag", "HGB_raw_features_only", "LR_shuffled_labels"]
def evaluate(G, models, thr, tag, ancestors=True):
    rows = []; pooled = {}
    for m in METHODS:
        S = [scores(m, models, g["F"]) for g in G]; pooled[m] = (np.concatenate(S), np.concatenate([g["y"] for g in G]))
        for s, g in zip(S, G):
            M = to_mat(s); T = truth_set(g["y"]); dap, sap = ap_scores(M, T, d); r = dict(split=tag, gid=g["gid"], structure=g["structure"], density=g["density"], c=g["c"], method=m, AP_dir=dap, AP_skel=sap, AP_anc=ap1(s, g["ya"]), Brier=float(np.mean((s - g["y"]) ** 2)), n_truth=len(T))
            for proj in (False, True):
                e = greedy_dag(M, thr[(m, proj)]) if proj else edge_set(M, thr[(m, False)]); P, R, F1, SHD = prf_shd(e, T); sfx = "_proj" if proj else ""
                r.update({f"P{sfx}": P, f"R{sfx}": R, f"F1{sfx}": F1, f"SHD{sfx}": SHD, f"n_pred{sfx}": len(e), f"cyclic{sfx}": (not is_acyclic(e, d))})
            rows.append(r)
    return pd.DataFrame(rows), pooled
def main():
    t0 = time.time(); Gtr, Gva, Gte = load("train"), load("val"), load("test"); models, hplog = fit_models(Gtr, Gva); hplog.to_csv(f"{OUT}/hyperparameter_log.csv", index=False)
    thr = {}
    for m in METHODS:
        Sv = [scores(m, models, g["F"]) for g in Gva]
        for proj in (False, True): thr[(m, proj)] = pick_thr(Sv, Gva, proj)
    json.dump({f"{m}|proj={p}": t for (m, p), t in thr.items()}, open(f"{OUT}/val_selected_thresholds.json", "w"), indent=1)
    Rv, _ = evaluate(Gva, models, thr, "val"); Rt, pooled = evaluate(Gte, models, thr, "test"); Rt.to_csv(f"{OUT}/test_per_graph.csv", index=False); Rv.to_csv(f"{OUT}/val_per_graph.csv", index=False)
    cal = []
    for m in METHODS:
        p, y = pooled[m]; cal.append(dict(method=m, Brier=float(np.mean((p - y) ** 2)), ECE=ece(p, y), prevalence=float(y.mean()), mean_score=float(p.mean())))
    pd.DataFrame(cal).to_csv(f"{OUT}/test_calibration.csv", index=False)
    # reliability table for the main probabilistic scorers
    rel = []
    for m in ("FA_bag", "LR", "MLP", "HGB"):
        p, y = pooled[m]; b = np.minimum((p * 10).astype(int), 9)
        for k in range(10):
            mk = b == k
            if mk.any(): rel.append(dict(method=m, bin=k, n=int(mk.sum()), mean_score=float(p[mk].mean()), obs_freq=float(y[mk].mean())))
    pd.DataFrame(rel).to_csv(f"{OUT}/test_reliability_bins.csv", index=False)
    # ----- Task 4: unseen heavy-tailed additive SEM, NO retraining, thresholds from RMLM val
    sem_rows = []; sgraphs = []
    for k, c in enumerate([0.0] * 15 + [2.0] * 15):
        gid = 9000 + k; f = f"../results/v6/features/sem{gid}.npz"
        if os.path.exists(f): z = np.load(f); F, y, ya = z["F"], z["y"], z["ya"]
        else:
            X, direct, anc = sim_sem(30, 2285, 0.1, c, gid); F, _ = features(X, 20, gid); yy = np.zeros((d, d), bool); ya_ = np.zeros((d, d), bool)
            for (j, i) in direct: yy[j, i] = True
            for (j, i) in anc: ya_[j, i] = True
            y, ya = yy[OFF], ya_[OFF]; np.savez_compressed(f, F=F, y=y, ya=ya)
        sgraphs.append(dict(gid=gid, F=F, y=y, ya=ya, structure="sem", density=0.1, c=c, feat_runtime=np.nan))
    Rs, pooled_s = evaluate(sgraphs, models, thr, "sem"); Rs.to_csv(f"{OUT}/sem_per_graph.csv", index=False)
    # ----- summaries (paired differences vs FA_bag on test)
    base = Rt[Rt.method == "FA_bag"].set_index("gid"); S = []
    for tag, R in (("test", Rt), ("sem_unseen", Rs)):
        base = R[R.method == "FA_bag"].set_index("gid")
        for m in METHODS:
            r = R[R.method == m].set_index("gid"); row = dict(split=tag, method=m, n_graphs=len(r))
            for col in ("AP_dir", "AP_skel", "AP_anc", "F1", "P", "R", "SHD", "F1_proj", "P_proj", "R_proj", "SHD_proj", "Brier"):
                row[col] = r[col].mean(); df = r[col] - base[col]; row[f"d_{col}_vs_FA_bag"] = df.mean(); row[f"se_d_{col}"] = df.std(ddof=1) / np.sqrt(len(df)); row[f"win_{col}"] = float((df > 0).mean()) if col not in ("SHD", "SHD_proj", "Brier") else float((df < 0).mean())
            row["cyclic_frac_thresholded"] = r["cyclic"].mean(); row["cyclic_frac_projected"] = r["cyclic_proj"].mean(); S.append(row)
    S = pd.DataFrame(S); S.to_csv(f"{OUT}/summary.csv", index=False)
    pd.set_option("display.width", 250); print(S[["split", "method", "AP_dir", "AP_anc", "F1", "F1_proj", "SHD", "SHD_proj", "Brier", "d_AP_dir_vs_FA_bag", "se_d_AP_dir"]].round(3).to_string()); print(pd.DataFrame(cal).round(4).to_string()); print("total s", time.time() - t0)
    # breakdown by factor strength / structure on test
    B = Rt.groupby(["method", "c"]).AP_dir.mean().unstack().round(3); B.to_csv(f"{OUT}/test_AP_by_factor_strength.csv"); B2 = Rt.groupby(["method", "structure"]).AP_dir.mean().unstack().round(3); B2.to_csv(f"{OUT}/test_AP_by_structure.csv"); print(B.to_string()); print(B2.to_string())
if __name__ == "__main__":
    main()
