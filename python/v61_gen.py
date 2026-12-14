"""v61_gen.py - V6.1 graph generators (max-linear and additive SEM families) and feature extraction with per-graph saved arrays.
Labels saved per graph (ordered pairs j!=i, row-major): y = DIRECT/minimum-DAG edges of the generating model, ya = ancestor relation, yext = extremal-DAG target
 (max-linear: identical to y; linear additive SEM: minimum max-linear DAG of the coefficient matrix (I-B)^-1, an OPERATIONAL definition, see report; nonlinear SEM: not defined -> NaN-filled as all False with flag).
Usage: python v61_gen.py --set pool|B|C|D|E --workers 2"""
import argparse, os, json, time
import numpy as np
from multiprocessing import Pool
from rmlm.fast_lib import *
from v6_common import *
from v6_features import gen_C, boot, FEATS
from factor_robust import resid_losses
from consensus_order import mbb
from baseline_order import tail_coef_scores
from oos_tail_dependence import emp_chi
from v5_bench import margin_matrix
from scipy.stats import rankdata
OUT = "../results/v61/features"
def frechet_a(rng, size, alpha=2.0): return (-np.log(rng.uniform(size=size))) ** (-1.0 / alpha)
def noise(rng, size, kind, alpha):
    if kind == "frechet": return frechet_a(rng, size, alpha)
    if kind == "lognormal": return np.exp(1.5 * rng.standard_normal(size))
    raise ValueError(kind)
def add_factor(X, rng, c, alpha_f):
    return X if c <= 0 else X + c * rng.uniform(0.3, 1.0, X.shape[1])[None] * frechet_a(rng, len(X), alpha_f)[:, None]
def gen_ml(s):
    rng = np.random.default_rng(s["gid"]); d, n = s["d"], s["n"]; A = A_from_C(gen_C(d, s["structure"], s["density"], rng)); p = rng.permutation(d); A = A[np.ix_(p, p)]
    X = add_factor(sample_from_A(A, n, rng), rng, s["c"], s.get("alpha_f", 2.0)); T = hard_threshold_dag(A, TRUTH_DELTA); return X, T, reach_edges(A), T, True
def gen_sem(s):
    rng = np.random.default_rng(s["gid"]); d, n = s["d"], s["n"]; perm = rng.permutation(d); B = np.zeros((d, d)); hubs = set(rng.choice(d, 3, replace=False).tolist())
    for a in range(d):
        for b in range(a):
            pr = s["density"] if s["family"] != "linear_hub" else (0.4 if perm[b] in hubs else 0.04)
            if rng.random() < pr: B[perm[a], perm[b]] = rng.uniform(0.3, 0.7)      # edge perm[b] -> perm[a]
    eps = noise(rng, (n, d), s.get("noise", "frechet"), s.get("alpha", 2.0))
    if s["family"] == "nonlinear":
        X = np.zeros((n, d)); g = lambda x: x / (1 + 0.1 * np.log1p(x))
        for a in range(d):
            i = perm[a]; X[:, i] = eps[:, i] + (g(X) @ B[i]) if B[i].any() else eps[:, i]
    else: X = np.linalg.solve(np.eye(d) - B, eps.T).T
    X = add_factor(X, rng, s["c"], 2.0)
    direct = {(j, i) for i in range(d) for j in range(d) if B[i, j] > 0}; R = np.linalg.matrix_power(np.eye(d) + (B > 0), d) > 0; anc = {(j, i) for i in range(d) for j in range(d) if i != j and R[i, j]}
    ext = hard_threshold_dag(np.linalg.inv(np.eye(d) - B), TRUTH_DELTA) if s["family"] != "nonlinear" else set()
    return X, direct, anc, ext, s["family"] != "nonlinear"
def boot2(X, B, seed):
    rng = np.random.default_rng(seed); d = X.shape[1]; n = len(X); k1, k2 = int(.11 * n), int(.04 * n); e0, A0, g0 = pipeline(X, 1.3, 0.1, k1, k2, 0.1); Mg, Cf = margin_matrix(A0); F = np.zeros((d, d)); O = np.zeros((d, d))
    for _ in range(B):
        eb, _, gb = pipeline(mbb(X, 20, rng), 1.3, 0.1, k1, k2, 0.1)
        for (j, i) in eb: F[j, i] += 1
        rk = np.zeros(d)
        for g, nodes in enumerate(gb):
            for v in nodes: rk[v] = g
        O += (rk[:, None] < rk[None, :])
    return F / B, O / B, Mg, Cf, A0
def features2(X, B=20, seed=0):
    d = X.shape[1]; Xa = resid_losses(X); Fr, Or, Mr, Cr, Ar = boot2(X, B, seed); Fa, Oa, Ma, Ca, Aa = boot2(Xa, B, seed); chi = emp_chi(X); np.fill_diagonal(chi, 0); R = np.abs(np.corrcoef(rankdata(X, axis=0).T)); np.fill_diagonal(R, 0)
    sr, sa = tail_coef_scores(X), tail_coef_scores(Xa); Z = rankdata(X, axis=0); Z = Z - Z.mean(0); u, s, vt = np.linalg.svd(Z / Z.std(0), full_matrices=False); load = np.abs(vt[0]); share = s[0] ** 2 / (s ** 2).sum()
    J, I = np.meshgrid(np.arange(d), np.arange(d), indexing="ij"); off = ~np.eye(d, dtype=bool)
    cols = [Fr, Fa, Fr.T, Fa.T, Mr, Ma, Cr, Ca, Or, Oa, chi, R, sr[J] - sr[I], sa[J] - sa[I], load[J], load[I], Fa.sum(1)[J], Fa.sum(0)[I], np.full((d, d), share), np.full((d, d), chi[off].mean()), np.full((d, d), (Fa >= .5).sum())]
    return np.stack([c[off] for c in cols], axis=1), off, Aa, Ar
def work(s):
    f = f"{OUT}/{s['name']}.npz"
    if os.path.exists(f): return s["name"]
    t0 = time.time(); X, T, an, ext, ext_ok = (gen_ml if s["kind"] == "ml" else gen_sem)(s); d = X.shape[1]; F, off, Aa, Ar = features2(X, 20, s["gid"]); lab = []
    for S in (T, an, ext):
        y = np.zeros((d, d), bool)
        for (j, i) in S: y[j, i] = True
        lab.append(y[off])
    np.savez_compressed(f, F=F, y=lab[0], ya=lab[1], yext=lab[2], ext_ok=ext_ok, Aadj=Aa, Araw=Ar, meta=json.dumps(s), runtime=time.time() - t0); return s["name"]
def specs(name):
    L = []
    def ml(gid, **kw): 
        r = np.random.default_rng(10 ** 6 + gid); s = dict(kind="ml", gid=gid, d=30, n=2285, structure=["er", "hub", "layered"][int(r.integers(3))], density=float(r.choice([.05, .1, .15])), c=float(r.choice([0., 1., 2., 4.]))); s.update(kw); return s
    def sem(gid, **kw):
        s = dict(kind="sem", gid=gid, d=30, n=2285, family="linear_er", density=0.1, c=0.0, noise="frechet", alpha=2.0); s.update(kw); return s
    if name == "pool": L = [ml(g) | dict(set="pool") for g in range(10000, 10300)]
    if name == "B":
        for k, (tag, kw) in enumerate([("dens0.02", dict(density=.02)), ("dens0.25", dict(density=.25, structure="er")), ("c0.5", dict(c=.5)), ("c8", dict(c=8.))]):
            L += [ml(11000 + 100 * k + r, **kw) | dict(set="B_" + tag) for r in range(12)]
    if name == "C":
        for k, (tag, kw, m) in enumerate([("d15", dict(d=15), 12), ("d50", dict(d=50), 10), ("n600", dict(n=600), 12), ("n6000", dict(n=6000), 12)]):
            L += [ml(12000 + 100 * k + r, **kw) | dict(set="C_" + tag) for r in range(m)]
    if name == "D":
        for k, (tag, kind, kw) in enumerate([("ml_factor_alpha1.5", "ml", dict(alpha_f=1.5)), ("ml_factor_alpha4", "ml", dict(alpha_f=4.0)), ("sem_lognormal", "sem", dict(noise="lognormal")), ("sem_frechet1.5", "sem", dict(alpha=1.5)), ("sem_frechet4", "sem", dict(alpha=4.0))]):
            for r in range(12):
                c = 2.0 if r % 2 else 0.0; L.append((ml(13000 + 100 * k + r, c=c, **kw) if kind == "ml" else sem(13000 + 100 * k + r, c=c, **kw)) | dict(set="D_" + tag))
    if name == "E":
        for k, fam in enumerate(["linear_er", "linear_hub", "nonlinear"]):
            for c in (0.0, 2.0): L += [sem(14000 + 1000 * k + 100 * int(c) + r, family=fam, c=c) | dict(set=f"E_{fam}") for r in range(10)]
    for s in L: s["name"] = f"{name}_{s['gid']}"
    return L
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--set", default="pool"); p.add_argument("--workers", type=int, default=2); p.add_argument("--limit", type=int, default=10 ** 9); a = p.parse_args(); os.makedirs(OUT, exist_ok=True); L = specs(a.set)[:a.limit]
    with Pool(a.workers) as P:
        for k, nm in enumerate(P.imap_unordered(work, L)): print(k, nm, flush=True)
