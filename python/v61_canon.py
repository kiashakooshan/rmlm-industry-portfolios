"""v61_canon.py - DIAGNOSTIC (not used for the main results): the RMLM estimator Phi is not permutation equivariant because Algorithm 1 returns each generation as sorted(node indices) and Algorithm 2 then
treats that within-generation order as a causal order. Here the within-generation order is instead given by a label-free data statistic (tail-coefficient score of the Frechet-transformed data, ascending or descending).
(1) equivariance of the adjusted bootstrap frequencies on the 24 permuted pool graphs; (2) directed AP of the adjusted B=20 bootstrap frequencies on split-0 validation (sign choice) and test graphs, original vs canonical order.
Usage: python v61_canon.py"""
import json, os
import numpy as np, pandas as pd
from multiprocessing import Pool
import rmlm.fast_lib as FL
from v61_gen import *
from v61_learn import ap1, ci, R
MODE = [None]; _orig = FL.algorithm1
def canon(X, a=1.3, eps=0.15, k=250):
    g = _orig(X, a, eps, k)
    if MODE[0] is None: return g
    sc = tail_coef_scores(X); sg = 1.0 if MODE[0] == "asc" else -1.0
    return [sorted(grp, key=lambda v: (sg * sc[v], v)) for grp in g]
FL.algorithm1 = canon
def graph(name):
    s = json.loads(str(np.load(f"{OUT}/{name}.npz", allow_pickle=True)["meta"])); return s, (gen_ml if s["kind"] == "ml" else gen_sem)(s)[0]
def job(a):
    name, mode, perm = a; MODE[0] = mode; s, X = graph(name); z = np.load(f"{OUT}/{name}.npz", allow_pickle=True); d = X.shape[1]; off = ~np.eye(d, dtype=bool); Xa = resid_losses(X)
    if perm:
        p = np.load(f"../results/v61/perm/{name}.npz")["perm"]; Fa = boot2(Xa[:, p], 20, s["gid"])[0]; Mo = np.zeros((d, d)); Mo[np.ix_(p, p)] = Fa; F0 = boot2(Xa, 20, s["gid"])[0]
        return dict(name=name, mode=mode, frac_pairs_changed=float((np.abs(Mo - F0)[off] > 1e-9).mean()), max_abs=float(np.abs(Mo - F0).max()))
    Fa = boot2(Xa, 20, s["gid"])[0]; return dict(name=name, mode=mode, AP_dir=ap1(Fa[off], z["y"]))
if __name__ == "__main__":
    sp = json.load(open(f"{R}/learn/splits.json"))[0] if False else json.load(open("../results/v61/learn/splits.json"))[0]; names = lambda ids: [f"pool_{g}" for g in ids]; modes = [None, "asc", "desc"]; out = "../results/v61/canon"; os.makedirs(out, exist_ok=True)
    with Pool(2) as P:
        eq = P.map(job, [(n, m, True) for m in modes for n in sorted(f[:-4] for f in os.listdir("../results/v61/perm"))]); pd.DataFrame(eq).to_csv(f"{out}/equivariance.csv", index=False); print(pd.DataFrame(eq).groupby("mode", dropna=False)[["frac_pairs_changed", "max_abs"]].mean())
        ap = P.map(job, [(n, m, False) for m in modes for n in names(sp["val"] + sp["test"])])
    D = pd.DataFrame(ap); D["split"] = np.where(D.name.isin(names(sp["val"])), "val", "test"); D.to_csv(f"{out}/AP_dir_per_graph.csv", index=False); D["mode"] = D["mode"].fillna("index_order"); print(D.groupby(["split", "mode"]).AP_dir.mean().unstack())
    v = D[D.split == "val"].groupby("mode").AP_dir.mean(); best = v[["asc", "desc"]].idxmax(); print("sign chosen on validation:", best); T = D[D.split == "test"].pivot(index="name", columns="mode", values="AP_dir"); print(ci(T[best] - T["index_order"]))
