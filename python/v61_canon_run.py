"""v61_canon_run.py - split-0 re-run of the full learning pipeline with the CANONICAL (label-free) within-generation order in Algorithm 1 (see v61_canon.py), to test (i) that the learned gain survives an exactly permutation-equivariant
feature pipeline and (ii) model-level permutation equivariance. Uses the SAME train/val/test graphs (split 0) as the main experiment. Outputs: results/v61/canon_run/. This variant is reported separately; it does not replace the main results."""
import json, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
import v61_canon as C; C.MODE[0] = "asc"
import v61_gen, v61_b40, v61_learn as L
from v61_gen import *
O = "../results/v61/canon_run"; FD = f"{O}/features"; BD = f"{O}/b40"; os.makedirs(FD, exist_ok=True); os.makedirs(BD, exist_ok=True); os.makedirs(f"{O}/perm", exist_ok=True)
SRC = "../results/v61/features"
def gen(name):
    s = json.loads(str(np.load(f"{SRC}/{name}.npz", allow_pickle=True)["meta"])); v61_gen.OUT = FD; v61_gen.work(s); v61_b40.OUT = FD; v61_b40.O = BD; v61_b40.work(name); return name
def permfeat(name):
    s = json.loads(str(np.load(f"{SRC}/{name}.npz", allow_pickle=True)["meta"])); X = gen_ml(s)[0]; p = np.load(f"../results/v61/perm/{name}.npz")["perm"]; F, off, Aa, Ar = features2(X[:, p], 20, s["gid"]); np.savez_compressed(f"{O}/perm/{name}.npz", F=F, perm=p); return name
if __name__ == "__main__":
    sp = json.load(open("../results/v61/learn/splits.json"))[0]; names = [f"pool_{g}" for g in sp["train"] + sp["val"] + sp["test"]]; permnames = [n for n in sorted(f[:-4] for f in os.listdir("../results/v61/perm")) if n in set(names)]
    with Pool(2) as P:
        for k, n in enumerate(P.imap_unordered(gen, names)): print("gen", k, n, flush=True)
        for n in P.imap_unordered(permfeat, permnames): pass
    L.IN = FD; L.B40 = BD; G = {g["gid"]: g for g in L.load(["pool"])}; Gtr, Gva, Gte = ([G[i] for i in sp[k]] for k in ("train", "val", "test")); log = []
    models = L.fit_all(Gtr, Gva, log, 0, abl=["no_ctx"]); methods = L.MAIN; thr0, thr1, tau = L.select_thresholds(methods, Gva, models); rows = []
    for g in Gte: rows += L.eval_graph(g, methods, models, thr0, thr1, tau, 0)
    T = pd.DataFrame(rows); T.to_csv(f"{O}/test_per_graph_split0_canonical.csv", index=False); pd.DataFrame(log).to_csv(f"{O}/hyperparameter_log.csv", index=False)
    old = pd.read_csv("../results/v61/learn/test_per_graph.csv").drop_duplicates(["split", "gid", "method"]); old = old[old.split == 0]; out = []
    for m in methods:
        a = T[T.method == m].set_index("gid"); b = T[T.method == "FA_bag_B40"].set_index("gid"); o = old[old.method == m].set_index("gid").loc[a.index]; c1 = L.ci(a.AP_dir - b.AP_dir); c2 = L.ci(a.AP_dir - o.AP_dir)
        out.append(dict(method=m, AP_dir_canonical=a.AP_dir.mean(), AP_dir_original_pipeline=o.AP_dir.mean(), d_vs_FA_bag_B40_canonical=c1["mean"], lo=c1["lo"], hi=c1["hi"], d_canonical_minus_original=c2["mean"], lo2=c2["lo"], hi2=c2["hi"], F1_canonical=a.F1_none.mean(), F1_original=o.F1_none.mean()))
    pd.DataFrame(out).to_csv(f"{O}/summary_split0.csv", index=False); print(pd.DataFrame(out).round(3).to_string())
    # model-level permutation equivariance with the canonical pipeline
    rs = []
    for n in permnames:
        g = G[int(n.split("_")[1])]; z = np.load(f"{O}/perm/{n}.npz"); p = z["perm"]; d = g["d"]; D = np.abs(np.stack([_ for _ in [np.zeros(1)]], 0)) if False else None
        def unperm(v): M = np.zeros((d, d)); M[np.ix_(p, p)] = L.to_mat(v, d); return M[~np.eye(d, dtype=bool)]
        Fp = np.stack([unperm(z["F"][:, k]) for k in range(21)], 1); gp = dict(g); gp["F"] = Fp
        for m in ["FA_bag", "fixed_fusion", "LR", "MLP", "HGB"]: s0 = L.score(m, g, models); s1 = L.score(m, gp, models); rs.append(dict(graph=n, method=m, max_abs_score_diff=np.abs(s0 - s1).max(), frac_pairs_gt_1e3=float((np.abs(s0 - s1) > 1e-3).mean())))
        rs.append(dict(graph=n, method="_features_max_abs_diff", max_abs_score_diff=float(np.abs(Fp - g["F"]).max()), frac_pairs_gt_1e3=float((np.abs(Fp - g["F"]) > 1e-6).any(1).mean())))
    R_ = pd.DataFrame(rs); R_.to_csv(f"{O}/model_equivariance_per_graph.csv", index=False); S = R_.groupby("method").agg(n=("graph", "nunique"), max_abs=("max_abs_score_diff", "max"), mean_frac_pairs=("frac_pairs_gt_1e3", "mean")); S.to_csv(f"{O}/model_equivariance_summary.csv"); print(S)
