"""v61_collect.py - aggregates V6.1: paired graph-level CIs, ablation/symbolic/calibration/OOD/LOFO tables, reliability plots and results/v61/V61_RESULTS.csv (long format)."""
import os, pickle, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from v61_learn import ci, ece_w, ece_q, cal_slope, citl, MAIN, ABL, R, logit
TB = f"{R}/tables"; os.makedirs(TB, exist_ok=True); os.makedirs(f"{R}/plots", exist_ok=True); RES = []
def add(exp, sset, method, metric, vals, ref=None, refvals=None):
    v = np.asarray(vals, float); r = dict(experiment=exp, set=sset, method=method, metric=metric, n_graphs=int(np.sum(~np.isnan(v))), mean=float(np.nanmean(v)) if len(v) else np.nan, sd_across_graphs=float(np.nanstd(v, ddof=1)) if len(v) > 1 else np.nan)
    if refvals is not None:
        d = v - np.asarray(refvals, float); c = ci(d); r.update(ref=ref, diff=c["mean"], se=c["se"], ci95_lo=c["lo"], ci95_hi=c["hi"], boot_lo=c["boot_lo"], boot_hi=c["boot_hi"], win_rate=c["win"])
    RES.append(r); return r
T = pd.read_csv(f"{R}/learn/test_per_graph.csv").drop_duplicates(["split", "gid", "method"]); mk = lambda df, col: df.pivot(index="gid", columns="method", values=col)
METRICS = ["AP_dir", "AP_skel", "AP_anc", "F1_none", "F1_proj", "F1_projML", "SHD_none", "SHD_proj", "SHD_projML", "P_none", "R_none", "Brier"]
# ---- 1. main comparison on 120 independent test graphs
rows = []
for met in METRICS:
    W = mk(T, met)
    for m in MAIN:
        if m not in W or W[m].isna().all(): continue
        r1 = add("main_120", "all_test", m, met, W[m].values, "FA_bag", W["FA_bag"].values); r2 = add("main_120_vs_B40", "all_test", m, met, W[m].values, "FA_bag_B40", W["FA_bag_B40"].values)
        rows.append(dict(metric=met, method=m, mean=r1["mean"], d_vs_FA_bag=r1["diff"], lo=r1["ci95_lo"], hi=r1["ci95_hi"], boot_lo=r1["boot_lo"], boot_hi=r1["boot_hi"], win=r1["win_rate"], d_vs_B40=r2["diff"], lo40=r2["ci95_lo"], hi40=r2["ci95_hi"], boot_lo40=r2["boot_lo"], boot_hi40=r2["boot_hi"], win40=r2["win_rate"]))
pd.DataFrame(rows).to_csv(f"{TB}/main_120_test_graphs.csv", index=False)
# per split
ps = []
for s in (0, 1, 2):
    Ts = T[T.split == s]
    for met in ("AP_dir", "AP_anc", "F1_none", "SHD_none"):
        W = mk(Ts, met)
        for m in MAIN:
            r = add(f"split{s}", "test40", m, met, W[m].values, "FA_bag_B40", W["FA_bag_B40"].values); ps.append(dict(split=s, metric=met, method=m, mean=r["mean"], d_vs_B40=r["diff"], lo=r["ci95_lo"], hi=r["ci95_hi"], win=r["win_rate"]))
pd.DataFrame(ps).to_csv(f"{TB}/per_split.csv", index=False)
# by factor strength / family (descriptive)
for key in ("c", "family"):
    T.groupby(["method", key]).AP_dir.mean().unstack().loc[[m for m in MAIN if m in T.method.unique()]].round(3).to_csv(f"{TB}/AP_dir_by_{key}.csv")
# ---- 2. ablations
ab = []
W = mk(T, "AP_dir"); W2 = mk(T, "AP_anc"); W3 = mk(T, "F1_none")
for model in ("LR", "MLP", "HGB"):
    for fs in ["full"] + ABL:
        m = model if fs == "full" else f"{model}|{fs}"; r = add("ablation", fs, m, "AP_dir", W[m].values, "FA_bag_B40", W["FA_bag_B40"].values); r2 = add("ablation", fs, m, "AP_anc", W2[m].values, "FA_bag_B40", W2["FA_bag_B40"].values); r3 = add("ablation", fs, m, "F1_none", W3[m].values, "FA_bag_B40", W3["FA_bag_B40"].values)
        rf = add("ablation_vs_full", fs, m, "AP_dir", W[m].values, model, W[model].values) if fs != "full" else None
        ab.append(dict(model=model, feature_set=fs, n_features=(21 if fs == "full" else None), AP_dir=r["mean"], d_vs_B40=r["diff"], lo=r["ci95_lo"], hi=r["ci95_hi"], AP_anc=r2["mean"], F1=r3["mean"], d_vs_full=(rf["diff"] if rf else np.nan), lo_vs_full=(rf["ci95_lo"] if rf else np.nan), hi_vs_full=(rf["ci95_hi"] if rf else np.nan)))
pd.DataFrame(ab).to_csv(f"{TB}/ablation_AP_dir.csv", index=False)
# ---- 3. symbolic module
sy = []
for m in MAIN:
    for met in ("F1", "SHD", "P", "R"):
        a, b, c = (mk(T, f"{met}_{v}")[m].values for v in ("none", "proj", "projML"))
        r1 = add("symbolic", "all_test", m, f"{met}_proj_minus_none", b, "none", a); r2 = add("symbolic", "all_test", m, f"{met}_projML_minus_proj", c, "proj", b)
        sy.append(dict(method=m, metric=met, none=a.mean(), proj=b.mean(), projML=c.mean(), d_proj_none=r1["diff"], lo1=r1["ci95_lo"], hi1=r1["ci95_hi"], d_ML_proj=r2["diff"], lo2=r2["ci95_lo"], hi2=r2["ci95_hi"]))
    sy.append(dict(method=m, metric="frac_cyclic", none=mk(T, "cyc_none")[m].mean(), proj=mk(T, "cyc_proj")[m].mean(), projML=mk(T, "cyc_projML")[m].mean()))
pd.DataFrame(sy).to_csv(f"{TB}/symbolic.csv", index=False)
# ---- 4. calibration
store = pickle.load(open(f"{R}/learn/cal_store.pkl", "rb")); cal = []; plot = {}
for m in MAIN + ["LR_shuffled"]:
    S = [x for x in store if x["method"] == m]; p = np.concatenate([x["p"] for x in S]); pr = np.concatenate([x["p_re"] for x in S]); y = np.concatenate([x["y"] for x in S]).astype(float); plot[m] = (p, pr, y)
    for tag, q in (("raw", p), ("recal_val", pr)):
        sl, ic = cal_slope(q, y); cal.append(dict(level="pooled_120_graphs", method=m, scores=tag, Brier=float(np.mean((q - y) ** 2)), ECE_equal_width10=ece_w(q, y), ECE_equal_mass10=ece_q(q, y), slope=sl, intercept=ic, CITL=citl(q, y), mean_pred=float(q.mean()), prevalence=float(y.mean())))
        for s in (0, 1, 2):
            Ss = [x for x in S if x["split"] == s]; qq = np.concatenate([x["p" if tag == "raw" else "p_re"] for x in Ss]); yy = np.concatenate([x["y"] for x in Ss]).astype(float); sl2, ic2 = cal_slope(qq, yy)
            cal.append(dict(level=f"pooled_split{s}", method=m, scores=tag, Brier=float(np.mean((qq - yy) ** 2)), ECE_equal_width10=ece_w(qq, yy), ECE_equal_mass10=ece_q(qq, yy), slope=sl2, intercept=ic2, CITL=citl(qq, yy)))
        gb = np.array([np.mean((x["p" if tag == "raw" else "p_re"] - x["y"]) ** 2) for x in S]); ge = np.array([ece_w(x["p" if tag == "raw" else "p_re"], x["y"].astype(float)) for x in S]); ratio = np.array([x["p" if tag == "raw" else "p_re"].sum() / max(1, x["y"].sum()) for x in S])
        cal.append(dict(level="graph_level", method=m, scores=tag, Brier=gb.mean(), ECE_equal_width10=ge.mean(), exp_over_obs_edges_mean=ratio.mean(), exp_over_obs_edges_median=float(np.median(ratio)), exp_over_obs_edges_sd=ratio.std(ddof=1), n_graphs=len(S)))
        add("calibration", tag, m, "graph_Brier", gb)
Cb = {m: {x["gid"]: x for x in store if x["method"] == m} for m in ("FA_bag_B40",)}
for m in MAIN:
    for tag, key in (("raw", "p"), ("recal_val", "p_re")):
        S = {x["gid"]: x for x in store if x["method"] == m}; B40 = Cb["FA_bag_B40"]; g = sorted(S); a = [np.mean((S[k][key] - S[k]["y"]) ** 2) for k in g]; b = [np.mean((B40[k]["p"] - B40[k]["y"]) ** 2) for k in g]; add("calibration_paired", tag, m, "graph_Brier_vs_FA_bag_B40_raw", a, "FA_bag_B40_raw", b)
pd.DataFrame(cal).to_csv(f"{TB}/calibration.csv", index=False)
cols = {"FA_bag_B40": "#555555", "LR": "#1b9e77", "MLP": "#d95f02", "HGB": "#7570b3"}; EDG = np.array([0, .005, .01, .02, .05, .1, .2, .4, .6, .8, 1.0001]); fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); relrows = []
for k, (title, idx, logax) in enumerate([("raw scores, log-log (pooled, 120 test graphs)", 0, True), ("Platt-recalibrated on validation graphs, log-log", 1, True), ("recalibrated, linear", 1, False)]):
    ax[k].plot([1e-3 if logax else 0, 1], [1e-3 if logax else 0, 1], "k--", lw=1)
    for m, c in cols.items():
        p, pr, y = plot[m]; q = (p, pr)[idx]; b = np.digitize(q, EDG) - 1; xs, ys = [], []
        for j in range(len(EDG) - 1):
            mk_ = b == j
            if mk_.sum() >= 20:
                xs.append(q[mk_].mean()); ys.append(y[mk_].mean()); relrows.append(dict(method=m, scores=("raw", "recal_val")[idx], bin=f"[{EDG[j]:.3f},{min(EDG[j + 1], 1):.3f})", n_pairs=int(mk_.sum()), mean_pred=xs[-1], obs_freq=ys[-1]))
        ax[k].plot(xs, ys, "o-", color=c, label=m.replace("_", " "), ms=4, lw=1.2)
    if logax: ax[k].set_xscale("log"); ax[k].set_yscale("log"); ax[k].set_xlim(1e-3, 1); ax[k].set_ylim(1e-3, 1)
    ax[k].set_xlabel("mean predicted probability (fixed bins, >=20 pairs)"); ax[k].set_ylabel("observed edge frequency"); ax[k].set_title(title, fontsize=10); ax[k].grid(alpha=.3)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{R}/plots/reliability_pooled.png", dpi=150); plt.close(); pd.DataFrame(relrows).drop_duplicates().to_csv(f"{TB}/reliability_bins.csv", index=False)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
for k, m in enumerate(cols):
    S = [x for x in store if x["method"] == m]; ratio = [x["p_re"].sum() / max(1, x["y"].sum()) for x in S]; ratio_raw = [x["p"].sum() / max(1, x["y"].sum()) for x in S]
    ax[k].hist(ratio_raw, bins=np.linspace(0, 3, 31), alpha=.55, label="raw", color="#999999"); ax[k].hist(ratio, bins=np.linspace(0, 3, 31), alpha=.6, label="recalibrated", color=cols[m]); ax[k].axvline(1, color="k", ls="--", lw=1); ax[k].set_title(m.replace("_", " "), fontsize=10); ax[k].set_xlabel("expected / observed edges per graph")
ax[0].set_ylabel("graphs"); ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{R}/plots/graph_level_calibration.png", dpi=150); plt.close()
# ---- 5. OOD
O = pd.read_csv(f"{R}/learn/ood_per_graph_per_model.csv"); num = ["AP_dir", "AP_skel", "AP_anc", "AP_ext", "F1_none", "F1_proj", "F1_projML", "SHD_none", "SHD_proj", "F1ext_none", "F1ext_proj", "SHDext_none", "SHDext_proj", "Brier"]
O = O.groupby(["set", "gid", "kind", "method"], as_index=False)[num].mean(); od = []
for sset, Dd in O.groupby("set"):
    for met in ("AP_dir", "AP_ext", "AP_anc", "F1_none", "F1_proj", "F1ext_none", "SHD_none", "Brier"):
        Wd = Dd.pivot(index="gid", columns="method", values=met)
        for m in MAIN:
            if m not in Wd or Wd[m].isna().all(): continue
            r = add("ood", sset, m, met, Wd[m].values, "FA_bag", Wd["FA_bag"].values); row = dict(set=sset, metric=met, method=m, n=r["n_graphs"], mean=r["mean"], d_vs_FA_bag=r["diff"], lo=r["ci95_lo"], hi=r["ci95_hi"], win=r["win_rate"])
            if "FA_bag_B40" in Wd and not Wd["FA_bag_B40"].isna().all(): r2 = add("ood_vs_B40", sset, m, met, Wd[m].values, "FA_bag_B40", Wd["FA_bag_B40"].values); row.update(d_vs_B40=r2["diff"], lo40=r2["ci95_lo"], hi40=r2["ci95_hi"])
            od.append(row)
pd.DataFrame(od).to_csv(f"{TB}/ood.csv", index=False)
# ---- 6. leave-one-family-out
if os.path.exists(f"{R}/learn/lofo_per_graph.csv"):
    Lf = pd.read_csv(f"{R}/learn/lofo_per_graph.csv"); lo = []
    for f in ("er", "hub", "layered"):
        D = Lf[Lf.split == f"lofo_{f}"]; Wl = D.pivot(index="gid", columns="method", values="AP_dir"); Tf = T[T.family == f]; Wm = mk(Tf, "AP_dir"); com = Wm.index
        for m in MAIN:
            if m in ("raw_bag", "FA_bag", "FA_bag_B40", "fixed_fusion"): continue
            r = add("lofo", f"heldout_{f}", m, "AP_dir", Wl[m].values, "FA_bag_B40", Wl["FA_bag_B40"].values); r2 = add("lofo_vs_infamily", f"heldout_{f}", m, "AP_dir", Wl.loc[com, m].values, "in_family_model_same_graphs", Wm.loc[com, m].values)
            lo.append(dict(heldout=f, method=m, n_graphs=r["n_graphs"], AP_dir_LOFO=r["mean"], d_vs_B40=r["diff"], lo=r["ci95_lo"], hi=r["ci95_hi"], win=r["win_rate"], n_common=len(com), d_vs_infamily_model=r2["diff"], lo_in=r2["ci95_lo"], hi_in=r2["ci95_hi"], FA_bag_B40=Wl["FA_bag_B40"].mean()))
    pd.DataFrame(lo).to_csv(f"{TB}/lofo.csv", index=False)
Q = pd.DataFrame(RES); Q.to_csv(f"{R}/V61_RESULTS.csv", index=False); print(len(Q), "rows")
