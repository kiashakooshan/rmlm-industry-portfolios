"""v62_rescore.py - METRIC CORRECTION. Re-scores the SAVED V6.1 models/features (no retraining, no new data) with the shared tie-aware AP, for validation, test (120 graphs), ablations and OOD graphs;
reproduces the independent check on results/v61/learn/cal_store.pkl; exports plain scores/labels (NPZ, no pickle). Outputs in results/v62/metric_correction/."""
import os, json, pickle, glob
import numpy as np, pandas as pd
import v62_patch; L = v62_patch.install()
from v62_metrics import average_precision
O = "../results/v62/metric_correction"; os.makedirs(O, exist_ok=True); R = L.R
def boot_ci(d, nb=5000, seed=0):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; rng = np.random.default_rng(seed); b = rng.choice(d, (nb, len(d))).mean(1); return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
pool = {g["gid"]: g for g in L.load(["pool"])}; ood = L.load(["B", "C", "D", "E"]); sp = json.load(open(f"{R}/learn/splits.json")); old_test = pd.read_csv(f"{R}/learn/test_per_graph.csv").drop_duplicates(["split", "gid", "method"]); old_val = pd.read_csv(f"{R}/learn/val_per_graph.csv").drop_duplicates(["split", "gid", "method"]); old_ood = pd.read_csv(f"{R}/learn/ood_per_graph_per_model.csv").drop_duplicates(["split", "gid", "method"])
ABLM = [f"{n}|{fs}" for fs in L.ABL for n in ("LR", "MLP", "HGB")]; METH = list(dict.fromkeys(L.MAIN + ABLM + ["LR_shuffled"])); rows = {"test": [], "val": [], "ood": []}; store = {"test": {}, "val": {}, "ood": {}}
for s in range(3):
    pk = pickle.load(open(f"{R}/models/split{s}.pkl", "rb")); models, thr0, thr1, tau = pk["models"], pk["thr0"], pk["thr1"], pk["tau"]
    for tag, ids, ms in (("test", sp[s]["test"], METH), ("val", sp[s]["val"], L.MAIN)):
        for gid in ids:
            g = pool[gid]; rows[tag] += L.eval_graph(g, ms, models, thr0, thr1, tau, s)
            for m in ms: store[tag].setdefault(m, {})[gid] = L.score(m, g, models).astype(np.float32)
            store[tag].setdefault("_labels", {})[gid] = (g["y"], g["ya"], g["yext"])
    for g in ood:
        rows["ood"] += L.eval_graph(g, L.MAIN, models, thr0, thr1, tau, s)
        for m in L.MAIN:
            if m == "FA_bag_B40" and g["F40"] is None: continue
            store["ood"].setdefault(f"split{s}__{m}", {})[g["gid"]] = L.score(m, g, models).astype(np.float32)
        store["ood"].setdefault("_labels", {})[g["gid"]] = (g["y"], g["ya"], g["yext"])
    print("split", s, "done", flush=True)
NEW = {k: pd.DataFrame(v) for k, v in rows.items()}
for k in ("test", "val"): NEW[k] = NEW[k].drop_duplicates(["split", "gid", "method"])
NEW["ood"] = NEW["ood"].drop_duplicates(["split", "gid", "method"])
for k, old in (("test", old_test), ("val", old_val), ("ood", old_ood)):
    NEW[k].to_csv(f"{O}/{k}_per_graph_tieaware.csv", index=False)
    key = ["split", "gid", "method"]; m = NEW[k].merge(old, on=key, suffixes=("", "_legacy"))
    # reproducibility of the saved pipeline: all NON-AP columns must be identical to the V6.1 files
    cols = [c for c in NEW[k].columns if c not in key + ["AP_dir", "AP_skel", "AP_anc", "AP_ext", "family", "set", "kind"] and c + "_legacy" in m]
    bad = {c: float(np.nanmax(np.abs(m[c].astype(float) - m[c + "_legacy"].astype(float)))) for c in cols if np.nanmax(np.abs(m[c].astype(float) - m[c + "_legacy"].astype(float))) > 1e-9}
    print(k, "rows", len(m), "non-AP columns differing from V6.1 files:", bad or "none", flush=True)
    NEW[k + "_merged"] = m
# ---- METRIC_CORRECTION.csv
out = []
for k in ("test", "val", "ood"):
    m = NEW[k + "_merged"].copy(); m["gid"] = m["split"].astype(str) + "_" + m["gid"].astype(str) if k == "val" else m["gid"]      # validation graphs can repeat across splits
    if k == "ood": m = m.groupby(["set", "gid", "method"], as_index=False)[[c for c in m.columns if c.startswith("AP_")]].mean()
    for sset, D in ([("all", m)] if k != "ood" else list(m.groupby("set"))):
        for met in ("AP_dir", "AP_skel", "AP_anc", "AP_ext"):
            Wn = D.pivot(index="gid", columns="method", values=met); Wo = D.pivot(index="gid", columns="method", values=met + "_legacy")
            for meth in Wn.columns:
                r = dict(data=k, set=sset, target=met, method=meth, n_graphs=int(Wn[meth].notna().sum()), legacy_mean=float(Wo[meth].mean()), tieaware_mean=float(Wn[meth].mean()), change=float(Wn[meth].mean() - Wo[meth].mean()))
                if "FA_bag_B40" in Wn and meth != "FA_bag_B40" and Wn["FA_bag_B40"].notna().any():
                    for tag, W in (("legacy", Wo), ("tieaware", Wn)):
                        mu, lo, hi = boot_ci((W[meth] - W["FA_bag_B40"]).values); r.update({f"delta_vs_B40_{tag}": mu, f"delta_vs_B40_{tag}_pctCI_lo": lo, f"delta_vs_B40_{tag}_pctCI_hi": hi})
                out.append(r)
MC = pd.DataFrame(out); MC.to_csv(f"{O}/METRIC_CORRECTION.csv", index=False)
# ---- independent reproduction on cal_store.pkl (120 graphs x 10 methods, stored raw scores)
cs = pickle.load(open(f"{R}/learn/cal_store.pkl", "rb")); rep = []
from v61_learn import ap1 as _unused
def legacy(s, y):
    o = np.argsort(-s, kind="stable"); yy = y[o].astype(bool); tp = np.cumsum(yy); return float((tp[yy] / (np.arange(len(yy))[yy] + 1)).mean())
for meth in sorted({x["method"] for x in cs}):
    S = [x for x in cs if x["method"] == meth]; lg = np.array([legacy(x["p"], x["y"]) for x in S]); ta = np.array([average_precision(x["p"], x["y"]) for x in S]); rep.append(dict(method=meth, n_graphs=len(S), legacy_AP=lg.mean(), tieaware_AP=ta.mean(), n_negative_scores=int(sum((x["p"] < 0).sum() for x in S))))
rep = pd.DataFrame(rep); rep.to_csv(f"{O}/cal_store_reproduction.csv", index=False); print(rep.round(6).to_string(index=False))
B = {m: np.array([average_precision(x["p"], x["y"]) for x in sorted([z for z in cs if z["method"] == m], key=lambda z: z["gid"])]) for m in ("MLP", "FA_bag_B40")}; mu, lo, hi = boot_ci(B["MLP"] - B["FA_bag_B40"]); print("MLP - B40 tie-aware", mu, lo, hi)
# ---- plain score / label export (no pickle)
for k in ("test", "val", "ood"):
    labs = store[k].pop("_labels"); gids = sorted(labs); arrs = {"graph_ids": np.array(gids), "n_pairs": np.array([len(labs[g][0]) for g in gids]), "y_direct": np.concatenate([labs[g][0] for g in gids]), "y_ancestor": np.concatenate([labs[g][1] for g in gids]), "y_extremal_surrogate": np.concatenate([labs[g][2] for g in gids])}
    for meth, dd in store[k].items():
        gg = [g for g in gids if g in dd]
        if len(gg) == len(gids): arrs["score__" + meth.replace("|", "__")] = np.concatenate([dd[g] for g in gids])
        else: arrs["score__" + meth.replace("|", "__")] = np.concatenate([dd[g] for g in gg]); arrs["graphs__" + meth.replace("|", "__")] = np.array(gg)
    np.savez_compressed(f"{O}/scores_{k}.npz", **arrs)
print("done")
