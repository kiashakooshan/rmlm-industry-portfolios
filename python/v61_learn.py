"""v61_learn.py - V6.1 rigorous validation. Everything is graph-level: 3 independent splits of a 300-graph pool (disjoint test blocks of 40 -> 120 independent test graphs), validation-only selection,
feature-group ablations, calibration (+ validation-only recalibration), symbolic variants (none / greedy-DAG / greedy-DAG + coefficient-aware max-linear pruning), OOD families A-E, leave-one-family-out.
Usage (from python/): python v61_learn.py --stage main|lofo|all"""
import os, glob, json, time, pickle, argparse, warnings
import numpy as np, pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from v6_common import prf_shd, is_acyclic, edge_set
from v6_features import FEATS
warnings.filterwarnings("ignore")
IN = "../results/v61/features"; B40 = "../results/v61/b40"; R = "../results/v61"; FI = {f: k for k, f in enumerate(FEATS)}
G_ = lambda *n: [FI[x] for x in n]
FSETS = {"full": list(range(21)),
         "no_graph_diag": [k for k, f in enumerate(FEATS) if not f.startswith("g_")],
         "no_ctx": [k for k, f in enumerate(FEATS) if not f.startswith("g_") and f not in ("outstr_j", "instr_i")],
         "bootstrap_only": G_("freq_raw", "freq_adj", "rev_raw", "rev_adj"),
         "tail_only": G_("chi", "tc_raw", "tc_adj"),
         "order_only": G_("ostab_raw", "ostab_adj"),
         "adjusted_only": G_("freq_adj", "rev_adj", "margin_adj", "coef_adj", "ostab_adj", "tc_adj"),
         "raw_only": G_("freq_raw", "rev_raw", "margin_raw", "coef_raw", "ostab_raw", "tc_raw", "chi", "rho"),
         "raw_plus_adjusted": G_("freq_raw", "freq_adj", "rev_raw", "rev_adj", "margin_raw", "margin_adj", "coef_raw", "coef_adj", "ostab_raw", "ostab_adj", "tc_raw", "tc_adj", "chi", "rho")}
ABL = [k for k in FSETS if k not in ("full",)]
MAIN = ["raw_bag", "FA_bag", "FA_bag_B40", "fixed_fusion", "LR", "MLP", "HGB", "MLP|no_ctx", "HGB|no_ctx"]
THR = [.05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9]; TAUS = [0.02, 0.05, 0.1, 0.2, 0.3]
# ---------------------------------------------------------------- data
def load(prefixes):
    G = []
    for f in sorted(glob.glob(f"{IN}/*.npz")):
        nm = os.path.basename(f)[:-4]
        if nm.split("_")[0] not in prefixes: continue
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); d = m["d"]; off = ~np.eye(d, dtype=bool); g = dict(name=nm, gid=m["gid"], meta=m, set=m.get("set", ""), d=d, F=z["F"], y=z["y"], ya=z["ya"], yext=z["yext"], ext_ok=bool(z["ext_ok"]), Aadj=z["Aadj"], kind=m["kind"], runtime=float(z["runtime"]))
        b = f"{B40}/{nm}.npy"; g["F40"] = np.load(b)[off] if os.path.exists(b) else None; G.append(g)
    return G
def to_mat(v, d):
    M = np.zeros((d, d)); M[~np.eye(d, dtype=bool)] = v; return M
def tset(y, d):
    return {(int(j), int(i)) for j, i in zip(*np.where(to_mat(y.astype(float), d) > 0))}
def ap1(s, y):  # LEGACY tie handling; V6.1 archived numbers. v62_patch.install() replaces it with the tie-aware version for all V6.2 evaluations
    if not y.any(): return np.nan
    o = np.argsort(-s, kind="stable"); yy = y[o]; tp = np.cumsum(yy); return float((tp[yy] / (np.arange(len(yy))[yy] + 1)).mean())
def skel_ap(M, T, d):
    iu = np.triu_indices(d, 1); Y = np.zeros((d, d), bool)
    for (j, i) in T: Y[j, i] = True
    return ap1(np.maximum(M, M.T)[iu], (Y | Y.T)[iu])
# ---------------------------------------------------------------- symbolic module
def greedy_dag2(M, thr, sec):
    """greedy acyclic insertion by (score, secondary label-free score), index only as a last resort."""
    d = M.shape[0]; cand = sorted(((M[j, i], sec[j, i], -j, -i) for j in range(d) for i in range(d) if j != i and M[j, i] >= thr), reverse=True); reach = np.eye(d, dtype=bool); out = set()
    for s, s2, nj, ni in cand:
        j, i = -nj, -ni
        if reach[i, j]: continue
        out.add((j, i)); reach[np.ix_(reach[:, j], reach[i, :])] = True
    return out
def prune_ml(E, A, tau):
    """coefficient-aware max-linear consistency: drop (j,i) if some m has (j,m),(m,i) in E and Ahat[i,m]Ahat[m,j]/Ahat[m,m] >= (1-tau) Ahat[i,j].
    HARD for a true minimum max-linear DAG with exact coefficients; with ESTIMATED coefficients and tau>0 it is a HEURISTIC. Simultaneous (not sequential) removal."""
    out = set()
    for (j, i) in E:
        red = False
        if A[i, j] > 0:
            for m in range(A.shape[0]):
                if m in (i, j) or (j, m) not in E or (m, i) not in E or A[m, m] <= 0: continue
                if A[i, m] * A[m, j] / A[m, m] >= (1 - tau) * A[i, j]: red = True; break
        if not red: out.add((j, i))
    return out
# ---------------------------------------------------------------- models
GRIDS = {"LR": [dict(C=c) for c in (0.1, 1, 10)], "MLP": [dict(h=h, a=a) for h in ((16,), (32, 16)) for a in (1e-3, 1e-1)], "HGB": [dict(depth=dp, it=it) for dp in (2, 3) for it in (100, 200)]}
def build(name, hp, seed=0):
    if name == "LR": return make_pipeline(StandardScaler(), LogisticRegression(C=hp["C"], max_iter=2000))
    if name == "MLP": return make_pipeline(StandardScaler(), MLPClassifier(tuple(hp["h"]), alpha=hp["a"], max_iter=300, early_stopping=True, random_state=seed))
    return HistGradientBoostingClassifier(max_depth=hp["depth"], max_iter=hp["it"], learning_rate=0.05, l2_regularization=1.0, random_state=seed)
def stackF(G, cols):
    return np.vstack([g["F"][:, cols] for g in G]), np.concatenate([g["y"] for g in G])
def graph_ap_mean(m, G, cols):
    return float(np.nanmean([ap1(m.predict_proba(g["F"][:, cols])[:, 1], g["y"]) for g in G]))
def fit_all(Gtr, Gva, log, split, abl=None):
    abl = ABL if abl is None else abl
    X, y = stackF(Gtr, FSETS["full"]); best = {}
    for name, hps in GRIDS.items():
        b = None
        for hp in hps:
            t0 = time.time(); m = build(name, hp).fit(X, y); ap = graph_ap_mean(m, Gva, FSETS["full"]); log.append(dict(split=split, model=name, hp=json.dumps(hp), val_AP=ap, train_s=time.time() - t0))
            if b is None or ap > b[0]: b = (ap, hp, m)
        best[name] = (b[1], b[2])
    models = {n: (FSETS["full"], best[n][0], best[n][1]) for n in best}
    for fs in abl:                                              # ablations: model-type hyperparameters from the full-feature validation selection; refit on the subset
        cols = FSETS[fs]; Xs, ys = stackF(Gtr, cols)
        for name in ("LR", "MLP", "HGB"): models[f"{name}|{fs}"] = (cols, best[name][0], build(name, best[name][0]).fit(Xs, ys))
    rng = np.random.default_rng(split); models["LR_shuffled"] = (FSETS["full"], {"C": 1}, build("LR", {"C": 1}).fit(X, rng.permutation(y)))
    return models
def score(method, g, models):
    F = g["F"]
    if method == "raw_bag": return F[:, FI["freq_raw"]]
    if method == "FA_bag": return F[:, FI["freq_adj"]]
    if method == "FA_bag_B40": return g["F40"]
    if method == "fixed_fusion":
        mg = F[:, FI["margin_adj"]]; return 0.5 * F[:, FI["freq_adj"]] + 0.25 * F[:, FI["freq_raw"]] + 0.25 * mg / (mg.max() + 1e-12)
    cols, hp, m = models[method]; return m.predict_proba(F[:, cols])[:, 1]
# ---------------------------------------------------------------- selection on VALIDATION graphs only
def select_thresholds(methods, Gva, models):
    thr0, thr1, tau = {}, {}, {}; S = {m: [score(m, g, models) for g in Gva] for m in methods}
    for m in methods:
        T = [tset(g["y"], g["d"]) for g in Gva]; sec = [to_mat(g["F"][:, FI["margin_adj"]], g["d"]) for g in Gva]; Ms = [to_mat(s, g["d"]) for s, g in zip(S[m], Gva)]
        f0 = [(np.mean([prf_shd(edge_set(M, t), Tg)[2] for M, Tg in zip(Ms, T)]), t) for t in THR]; thr0[m] = max(f0)[1]
        if m in MAIN:
            f1 = [(np.mean([prf_shd(greedy_dag2(M, t, sc), Tg)[2] for M, Tg, sc in zip(Ms, T, sec)]), t) for t in THR]; thr1[m] = max(f1)[1]
            E1 = [greedy_dag2(M, thr1[m], sc) for M, sc in zip(Ms, sec)]; base = np.mean([prf_shd(E, Tg)[2] for E, Tg in zip(E1, T)]); best = (base, None)
            for ta in TAUS:
                f = np.mean([prf_shd(prune_ml(E, g["Aadj"], ta), Tg)[2] for E, Tg, g in zip(E1, T, Gva)])
                if f > best[0] + 1e-12: best = (f, ta)
            tau[m] = best[1]
    return thr0, thr1, tau
# ---------------------------------------------------------------- evaluation
def eval_graph(g, methods, models, thr0, thr1, tau, split):
    d = g["d"]; T = tset(g["y"], d); Te = tset(g["yext"], d) if g["ext_ok"] else None; sec = to_mat(g["F"][:, FI["margin_adj"]], d); rows = []
    for m in methods:
        if m == "FA_bag_B40" and g["F40"] is None: continue
        s = score(m, g, models); M = to_mat(s, d); r = dict(split=split, set=g["set"], gid=g["gid"], kind=g["kind"], family=g["meta"].get("structure", g["meta"].get("family")), c=g["meta"]["c"], d=d, method=m, n_truth=len(T), n_ext=(len(Te) if Te is not None else np.nan),
                                                              AP_dir=ap1(s, g["y"]), AP_skel=skel_ap(M, T, d), AP_anc=ap1(s, g["ya"]), AP_ext=(ap1(s, g["yext"]) if g["ext_ok"] else np.nan), Brier=float(np.mean((s - g["y"]) ** 2)), exp_edges=float(s.sum()))
        E = {"none": edge_set(M, thr0[m])}
        if m in MAIN:
            E["proj"] = greedy_dag2(M, thr1[m], sec)
            E["projML"] = prune_ml(E["proj"], g["Aadj"], tau[m]) if (g["kind"] == "ml" and tau[m] is not None) else E["proj"]
        for v, e in E.items():
            P, Rc, F1, SHD = prf_shd(e, T); r.update({f"P_{v}": P, f"R_{v}": Rc, f"F1_{v}": F1, f"SHD_{v}": SHD, f"n_{v}": len(e), f"cyc_{v}": (not is_acyclic(e, d))})
            if Te is not None: r[f"F1ext_{v}"] = prf_shd(e, Te)[2]; r[f"SHDext_{v}"] = prf_shd(e, Te)[3]
        rows.append(r)
    return rows
# ---------------------------------------------------------------- calibration
def logit(p): p = np.clip(p, 1e-3, 1 - 1e-3); return np.log(p / (1 - p))
def sig(z): return 1 / (1 + np.exp(-z))
def ece_w(p, y, k=10):
    b = np.minimum((p * k).astype(int), k - 1); return float(sum((b == q).mean() * abs(p[b == q].mean() - y[b == q].mean()) for q in range(k) if (b == q).any()))
def ece_q(p, y, k=10):
    o = np.argsort(p, kind="stable"); parts = np.array_split(o, k); return float(sum(len(ix) / len(p) * abs(p[ix].mean() - y[ix].mean()) for ix in parts))
def cal_slope(p, y):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y); return float(lr.coef_[0, 0]), float(lr.intercept_[0])
def citl(p, y):
    z = logit(p); f = lambda a: sig(z + a).mean() - y.mean()
    try: return float(brentq(f, -10, 10))
    except Exception: return np.nan
def platt(pv, yv):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(pv)[:, None], yv); return lambda p: lr.predict_proba(logit(p)[:, None])[:, 1]
def ci(diff, nb=2000, seed=0):
    diff = np.asarray(diff, float); diff = diff[~np.isnan(diff)]; n = len(diff); m = diff.mean(); se = diff.std(ddof=1) / np.sqrt(n); rng = np.random.default_rng(seed); bm = rng.choice(diff, (nb, n)).mean(1)
    return dict(n=n, mean=m, se=se, lo=m - 1.96 * se, hi=m + 1.96 * se, boot_lo=float(np.percentile(bm, 2.5)), boot_hi=float(np.percentile(bm, 97.5)), win=float((diff > 0).mean()))
# ---------------------------------------------------------------- main
def run_main(a):
    os.makedirs(f"{R}/learn", exist_ok=True); os.makedirs(f"{R}/models", exist_ok=True)
    pool = load(["pool"]); assert len(pool) == 300 and all(g["F40"] is not None for g in pool), "pool features or B40 baselines missing"
    ood = load(["B", "C", "D", "E"]); print("pool", len(pool), "ood", len(ood), flush=True)
    ids = np.random.default_rng(0).permutation(len(pool)); log = []; test_rows = []; val_rows = []; ood_rows = []; cal_store = []; abl_methods = [f"{n}|{fs}" for fs in ABL for n in ("LR", "MLP", "HGB")]; split_info = []
    for s in range(3):
        te = ids[40 * s:40 * s + 40]; rest = np.random.default_rng(100 + s).permutation([i for i in ids if i not in set(te)]); va = rest[:20]; tr = rest[20:180]
        assert not (set(te) & set(va)) and not (set(te) & set(tr)) and not (set(va) & set(tr)); gids = lambda ix: sorted(pool[i]["gid"] for i in ix); split_info.append(dict(split=s, train=gids(tr), val=gids(va), test=gids(te)))
        Gtr, Gva, Gte = [pool[i] for i in tr], [pool[i] for i in va], [pool[i] for i in te]; t0 = time.time(); models = fit_all(Gtr, Gva, log, s); print("split", s, "fit", round(time.time() - t0), "s", flush=True)
        methods = list(dict.fromkeys(MAIN + abl_methods + ["LR_shuffled"])); thr0, thr1, tau = select_thresholds(methods, Gva, models); pickle.dump(dict(models=models, thr0=thr0, thr1=thr1, tau=tau), open(f"{R}/models/split{s}.pkl", "wb"))
        for g in Gva: val_rows += eval_graph(g, MAIN, models, thr0, thr1, tau, s)
        for g in Gte: test_rows += eval_graph(g, methods, models, thr0, thr1, tau, s)
        # recalibration fitted on VALIDATION pairs only
        for m in MAIN + ["LR_shuffled"]:
            pv = np.concatenate([score(m, g, models) for g in Gva]); yv = np.concatenate([g["y"] for g in Gva]); f = platt(pv, yv)
            for g in Gte: p = score(m, g, models); cal_store.append(dict(split=s, method=m, gid=g["gid"], p=p, p_re=f(p), y=g["y"]))
        for g in ood: ood_rows += eval_graph(g, MAIN, models, thr0, thr1, tau, s)
        if s == 0:                                                            # MLP seed sensitivity (same hyperparameters, split 0)
            X, y = stackF(Gtr, FSETS["full"]); sd = []
            for seed in range(1, 6): m = build("MLP", models["MLP"][1], seed).fit(X, y); sd.append(dict(seed=seed, test_AP_dir=float(np.nanmean([ap1(m.predict_proba(g["F"])[:, 1], g["y"]) for g in Gte]))))
            pd.DataFrame(sd).to_csv(f"{R}/learn/mlp_seed_sensitivity_split0.csv", index=False)
    json.dump(split_info, open(f"{R}/learn/splits.json", "w")); pd.DataFrame(log).to_csv(f"{R}/learn/hyperparameter_log.csv", index=False)
    T = pd.DataFrame(test_rows); T.to_csv(f"{R}/learn/test_per_graph.csv", index=False); pd.DataFrame(val_rows).to_csv(f"{R}/learn/val_per_graph.csv", index=False); O = pd.DataFrame(ood_rows); O.to_csv(f"{R}/learn/ood_per_graph_per_model.csv", index=False)
    pickle.dump(cal_store, open(f"{R}/learn/cal_store.pkl", "wb"))
def run_lofo(a):
    pool = load(["pool"]); fam = np.array([g["meta"]["structure"] for g in pool]); rows = []; log = []; sel = {}
    for k, f in enumerate(["er", "hub", "layered"]):
        te = [g for g, fm in zip(pool, fam) if fm == f]; rest = [g for g, fm in zip(pool, fam) if fm != f]; rest = [rest[i] for i in np.random.default_rng(200 + k).permutation(len(rest))]; Gva, Gtr = rest[:20], rest[20:180]
        assert not ({g["gid"] for g in te} & {g["gid"] for g in Gtr + Gva}); models = fit_all(Gtr, Gva, log, 10 + k, abl=["no_ctx"]); thr0, thr1, tau = select_thresholds(MAIN, Gva, models)
        for g in te: rows += eval_graph(g, MAIN, models, thr0, thr1, tau, f"lofo_{f}")
        print("lofo", f, len(te), len(Gtr), flush=True)
    pd.DataFrame(rows).to_csv(f"{R}/learn/lofo_per_graph.csv", index=False); pd.DataFrame(log).to_csv(f"{R}/learn/lofo_hyperparameter_log.csv", index=False)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="main"); a = ap.parse_args()
    if a.stage in ("main", "all"): run_main(a)
    if a.stage in ("lofo", "all"): run_lofo(a)
