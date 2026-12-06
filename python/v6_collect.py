"""v6_collect.py - aggregates V6 Task 1 (fair60: paired CIs, calibration with corrected truth, cycles) and writes results/v6/V6_RESULTS.csv (all headline numbers, one row each)."""
import glob, numpy as np, pandas as pd
R = "../results/v6"; D = pd.concat(pd.read_csv(f) for f in glob.glob(f"{R}/fair60/fair60_c*.csv")); D.to_csv(f"{R}/fair60/fair60_raw_all.csv", index=False); rows = []
base = "fa_bag"
for c in (0.0, 2.0, 4.0):
    X = D[D.c == c]
    for m in X.method.unique():
        a = X[X.method == m].set_index("rep")
        for met in ("AP_dir", "AP_skel", "F1", "SHD"):
            row = dict(task="T1_fair60", c=c, method=m, metric=met, n=len(a), mean=a[met].mean())
            for ref in ("single_cont_margin", "bag"):
                b = X[X.method == ref].set_index("rep"); df = (a[met] - b[met]) if m != ref else None
                if df is not None:
                    se = df.std(ddof=1) / np.sqrt(len(df)); row[f"diff_vs_{ref}"] = df.mean(); row[f"ci95_lo_vs_{ref}"] = df.mean() - 1.96 * se; row[f"ci95_hi_vs_{ref}"] = df.mean() + 1.96 * se; row[f"win_vs_{ref}"] = float((df > 0).mean()) if met != "SHD" else float((df < 0).mean())
            if m in ("bag", "fa_bag"): row["cyclic_0.5"] = float(a.cyclic_at_0p5.mean()); row["cyclic_0.7"] = float(a.cyclic_at_0p7.mean())
            rows.append(row)
# calibration with corrected truth (saved freq matrices), pooled ordered pairs
cal = []
for c in (0, 2, 4):
    for key in ("bag", "fa_bag"):
        p, y = [], []
        for f in glob.glob(f"{R}/fair60/freq/c{c}_rep*.npz"):
            z = np.load(f); off = ~np.eye(30, dtype=bool); p.append(z[key][off]); y.append(z["truth"][off])
        p, y = np.concatenate(p), np.concatenate(y).astype(float); b = np.minimum((p * 10).astype(int), 9); e = sum((b == k).mean() * abs(p[b == k].mean() - y[b == k].mean()) for k in range(10) if (b == k).any())
        cal.append(dict(task="T1_calibration", c=float(c), method=key, metric="ECE", mean=e)); cal.append(dict(task="T1_calibration", c=float(c), method=key, metric="Brier", mean=float(np.mean((p - y) ** 2))))
        hi = p >= 0.9; cal.append(dict(task="T1_calibration", c=float(c), method=key, metric="obs_freq_of_pairs_with_freq>=0.9", mean=float(y[hi].mean()) if hi.any() else np.nan, n=int(hi.sum())))
rows += cal
L = pd.read_csv(f"{R}/learn/summary.csv")
for _, r in L.iterrows():
    for met in ("AP_dir", "AP_skel", "AP_anc", "F1", "P", "R", "SHD", "F1_proj", "SHD_proj", "Brier"):
        rows.append(dict(task=f"T2-4_{r.split}", method=r.method, metric=met, n=r.n_graphs, mean=r[met], diff_vs_FA_bag=r.get(f"d_{met}_vs_FA_bag"), se_diff=r.get(f"se_d_{met}"), win_vs_FA_bag=r.get(f"win_{met}")))
Q = pd.DataFrame(rows); Q.to_csv(f"{R}/V6_RESULTS.csv", index=False)
pd.set_option("display.width", 250)
print(Q[(Q.task == "T1_fair60") & Q.metric.isin(["AP_dir", "F1", "SHD"])].round(3)[["c", "method", "metric", "mean", "diff_vs_single_cont_margin", "ci95_lo_vs_single_cont_margin", "ci95_hi_vs_single_cont_margin", "win_vs_single_cont_margin", "diff_vs_bag", "cyclic_0.5", "cyclic_0.7"]].to_string())
print(pd.DataFrame(cal).round(4).to_string())
