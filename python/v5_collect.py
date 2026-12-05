"""v5_collect.py - aggregate V5 pilot results into results/v5/V5_RESULTS.csv (long format) and print the key tables."""
import glob, numpy as np, pandas as pd
R = "../results/v5/"; rows = []; out = []
def se(v): v = pd.Series(v).dropna(); return v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
B = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R + "bench/bench_c*.csv"))])
for (c, m), g in B.groupby(["c", "method"], sort=False):
    for k in ("AP_dir", "AP_skel", "precision", "recall", "F1", "SHD", "runtime_s", "AP_dir_oldtruth_delta0"): rows.append(dict(section="A_benchmark_corrected_truth", scenario=f"factor c={c:g}", method=m, metric=k, mean=g[k].mean(), se=se(g[k]), n=g[k].notna().sum()))
W = B.pivot_table(index=["c", "rep"], columns="method", values="AP_dir").reset_index()
pairs = [("fa_bag_L20", "single_binary"), ("fa_bag_L20", "single_cont_margin"), ("fa_bag_L20", "fa_single_cont_margin"), ("fa_bag_L20", "bag_L20"), ("bag_L20", "single_cont_margin"), ("fa_bag_L20", "fa_bag_fixedorder_L20"), ("fa_bag_L20", "fa_pca_bag_L20"), ("fa_bag_L20", "ORACLE_factor_removed_bag_L20(diagnostic)"), ("fa_bag_L5", "fa_bag_L20"), ("fa_bag_L40", "fa_bag_L20"), ("bag_L5", "bag_L20"), ("bag_L40", "bag_L20")]
for c, g in W.groupby("c"):
    for a, b in pairs:
        d = g[a] - g[b]; rows.append(dict(section="B_paired_difference_AP_dir", scenario=f"factor c={c:g}", method=f"{a} minus {b}", metric="AP_dir diff", mean=d.mean(), se=se(d), n=len(d), win_rate=float((d > 0).mean())))
for f, sec in ((R + "sem/sem_raw.csv", "C_heavy_tailed_additive_SEM"),):
    S = pd.read_csv(f)
    for (c, m), g in S.groupby(["c", "method"], sort=False):
        for k in ("AP_direct", "AP_ancestor", "AP_skeleton", "precision", "recall", "F1", "SHD"): rows.append(dict(section=sec, scenario=f"factor c={c:g}", method=m, metric=k, mean=g[k].mean(), se=se(g[k]), n=g[k].notna().sum()))
try:
    for f in sorted(glob.glob(R.replace("v5/", "baselines_fixedtruth/") + "baselines_raw_c*.csv")):
        T = pd.read_csv(f)
        for m, g in T.groupby("method"):
            for k in ("AP_directed", "AP_skeleton"): rows.append(dict(section="D_baselines_60reps_corrected_truth", scenario=f"factor c={g.c.iloc[0]:g}", method=m, metric=k, mean=g[k].mean(), se=se(g[k]), n=g[k].notna().sum()))
except Exception as e: print("baselines:", e)
P = pd.DataFrame(rows); P.to_csv(R + "V5_RESULTS.csv", index=False)
pd.set_option("display.width", 200)
t = P[(P.section == "A_benchmark_corrected_truth") & P.metric.isin(["AP_dir", "F1", "SHD"])].pivot_table(index="method", columns=["scenario", "metric"], values="mean", sort=False).round(3); print(t.to_string())
print(P[P.section == "B_paired_difference_AP_dir"][["scenario", "method", "mean", "se", "win_rate"]].round(3).to_string(index=False))
