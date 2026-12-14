"""v62_motifs.py - V6.2 section D: small coefficient-aware path-reasoning experiment (no GNN).
Development motif roots 30100-30147 (tuning), challenge cohort roots 31000-31047 (held out). Final motif range 42000+ is NOT touched.
Stages: exact A | controlled lognormal noise on A (sigma 0.02/0.05/0.10) | sampled raw clean RMLM data at two tail counts (Fast-Phi, historical).
Methods on the SAME provisional DAG and SAME coefficient matrix: generic, transitive_reduction, margin (prune_ml, tau tuned on dev),
weakest_matched, margin_ranked_matched, uncertainty rule (retain/remove/abstain, sequential with protected supports and recomputation).
Oracle coefficients are used only for the exact/noisy stages (code tests/ceilings); the sampled stage uses estimated coefficients only."""
import sys, os, itertools, json, numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "rmlm")
from rmlm import fast_lib as FL
import v62_ids as ids
from v61_learn import prune_ml
# maintenance (V6.2 follow-up): outputs go to a SEPARATE directory by default so the original archived results (results/v62/PATH_MOTIF_*) are never overwritten.
OUT = os.environ.get("V62_MOTIF_OUT", "../results/v62/maintenance/motif_fixed/"); os.makedirs(OUT, exist_ok=True)
LEGACY_SD = os.environ.get("V62_MOTIF_LEGACY_SD", "0") == "1"   # 1 reproduces the original (buggy) behaviour: <3 usable bootstrap draws -> sd=1e9
COUNT = []   # (z, r, gap_hat finite?, event) events when the band was unavailable
TIE = 1e-9
STRATA = ["indirect_only", "redundant_direct", "near_tie", "separated"]
VARIANTS = ["len2"] * 4 + ["len3"] * 4 + ["competing"] * 2 + ["small_diag"] * 2

def Aun(C):
    d = C.shape[0]; A = np.zeros((d, d))
    for i in reversed(range(d)):
        A[i, i] = C[i, i]
        for k in range(i + 1, d):
            if C[i, k] > 0: A[i, :] = np.maximum(A[i, :], C[i, k] * A[k, :])
    return A

def Hmat(A, support=None):
    d = A.shape[0]; H = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            if i == j or A[i, j] <= 0: continue
            H[i, j] = max([A[i, m] * A[m, j] / A[m, m] for m in range(d) if m not in (i, j) and A[i, m] > 0 and A[m, j] > 0 and A[m, m] > 0] + [0.0])
    return H

def make_fixture(root, stratum, variant):
    rs = ids.stream(root, "structure"); rw = ids.stream(root, "weights")
    need = 3 if variant == "len2" else 4
    d = int(rs.integers(need, 7)); nodes = np.sort(rs.choice(d, size=need, replace=False)); C = np.zeros((d, d))
    for k in range(d): C[k, k] = rw.uniform(0.7, 1.2)
    ps = list(nodes); i, j = ps[0], ps[-1]
    def edge(c, p, w=None):  # child c, parent p (p > c)
        C[c, p] = rw.uniform(0.6, 1.2) if w is None else w
    if variant == "len2":
        m = ps[1]; edge(m, j); edge(i, m)
    elif variant in ("len3", "small_diag"):
        m1, m2 = ps[2], ps[1]; edge(m1, j); edge(m2, m1); edge(i, m2)
        if variant == "small_diag": C[m2, m2] = 0.02
    else:  # competing: j->m->i and j->m'->i
        mp, m = ps[1], ps[2]; edge(m, j); edge(i, m); edge(mp, j); edge(i, mp)
    others = [k for k in range(d) if k not in ps]
    for o in others:  # extra nodes: attach randomly as parent/child of random nodes (no designated pair edges)
        for k in range(d):
            if k == o or {k, o} <= {i, j}: continue
            if rw.random() < 0.3:
                (c, p) = (min(k, o), max(k, o));
                if C[c, p] == 0 and not (c == i and p == j): C[c, p] = rw.uniform(0.5, 1.2)
    C[i, j] = 0
    A0 = Aun(C); Hij = max([A0[i, m] * A0[m, j] / A0[m, m] for m in range(d) if m not in (i, j) and A0[i, m] > 0 and A0[m, j] > 0] + [0.0])
    ratio = {"indirect_only": 0.0, "redundant_direct": float(rw.uniform(0.5, 0.95)), "near_tie": float(rw.uniform(1.03, 1.15)), "separated": float(rw.uniform(1.6, 2.5))}[stratum]
    C[i, j] = ratio * Hij / A0[j, j]
    A = Aun(C); A = A / np.linalg.norm(A, axis=1, keepdims=True)
    return dict(root=root, stratum=stratum, variant=variant, d=d, C=C, A=A, target=(j, i), ratio=ratio)

def truth(A):
    d = A.shape[0]; H = Hmat(A); reach = {(j, i) for i in range(d) for j in range(d) if i != j and A[i, j] > TIE}
    ess = {(j, i) for (j, i) in reach if A[i, j] > H[i, j] * (1 + 1e-9)}
    return reach, ess

# ---------------------------------------------------------------- rules
def gap_edge(A, e, E, floor=1e-6):
    """TWO-RETAINED-ARC rule (not a full path refit): log-gap of edge e=(j,i) against the best 2-hop product A[i,m]A[m,j]/A[m,m] through m whose supporting arcs (j,m),(m,i) are still retained in E; (inf,None) if none.
    Longer paths are only seen through the closure already contained in A (valid for exact A; estimated A is not refit after deletions)."""
    j, i = e; best, bm = 0.0, None
    for m in range(A.shape[0]):
        if m in (i, j) or (j, m) not in E or (m, i) not in E or A[m, m] <= floor: continue
        v = A[i, m] * A[m, j] / A[m, m]
        if v > best: best, bm = v, m
    if bm is None or A[i, j] <= 0: return np.inf, None
    return float(np.log(max(A[i, j], floor)) - np.log(max(best, floor))), bm

def transitive_reduction(E, d):
    out = set()
    for (j, i) in E:
        R = np.eye(d, dtype=bool)
        adj = np.zeros((d, d), dtype=bool)
        for (a, b) in E:
            if (a, b) != (j, i): adj[a, b] = True
        for _ in range(d): R = R | (R @ adj)
        # alternative path j -> ... -> i of length>=2 not using the edge itself
        if any(adj[j, m] and R[m, i] and m != i for m in range(d)): continue
        out.add((j, i))
    return out

def unc_rule(Ahat, E0, sd_fn, z, r):
    """sequential retain/remove/abstain. sd_fn(e,E)->sd of the log-gap (0 for exact). Removal needs gap<=r*sd+tol; certified essential if gap>z*sd; else abstain (retained, flagged)."""
    E = set(E0); protected = set(); dec = {}
    for e in sorted(E0, key=lambda e: gap_edge(Ahat, e, E0)[0]):
        g, m = gap_edge(Ahat, e, E)
        if m is None: dec[e] = "retain"; continue
        sd = sd_fn(e, E)
        if e in protected: dec[e] = "retain"; continue
        if not np.isfinite(sd) or sd < 0:   # uncertainty unavailable (<3 usable bootstrap draws): never remove, never certify -> abstain (kept in the graph, flagged)
            COUNT.append((z, r, bool(np.isfinite(g)), "legacy_remove" if LEGACY_SD else "abstain")); dec[e] = "abstain"; continue
        if g > z * sd + TIE: dec[e] = "retain"
        elif g <= r * sd + TIE:
            dec[e] = "remove"; E.discard(e); protected |= {(e[0], m), (m, e[1])}
        else: dec[e] = "abstain"
    return E, dec

def matched(Ahat, E0, n, key):
    order = sorted(E0, key=key); rem = set(order[:n]); return set(E0) - rem

def score(Eret, ess, reach, E0, dec=None):
    Eret = set(Eret); E0 = set(E0); removed = E0 - Eret
    fpr = len(removed - ess); er = len(removed & ess); fpk = len(Eret - ess); fn = len(ess - Eret); tp = len(Eret & ess)
    P = tp / len(Eret) if Eret else 1.0; R = tp / len(ess) if ess else 1.0; F1 = 2 * P * R / (P + R) if P + R else 0.0
    sk = lambda S: {frozenset(x) for x in S}
    cov = 1.0; risk = np.nan
    if dec is not None:
        decided = [e for e, v in dec.items() if v != "abstain"]; cov = len(decided) / max(1, len(dec))
        err = [(dec[e] == "remove" and e in ess) or (dec[e] == "retain" and e not in ess) for e in decided]; risk = float(np.mean(err)) if err else np.nan
    return dict(n_cand=len(E0), n_del=len(removed), fp_removed=fpr, ess_removed=er, fp_retained=fpk, fn=fn, tp=tp, precision=P, recall=R, f1=F1,
                shd_dir=len(Eret ^ ess), shd_skel=len(sk(Eret) ^ sk(ess)), coverage=cov, risk=risk, abstain=0 if dec is None else sum(v == "abstain" for v in dec.values()))

def run_methods(fx, Ahat, E0, sd_fn, params, label, recs, edge_recs, tune=False):
    A = fx["A"]; reach, ess = truth(A); d = A.shape[0]; out = {}
    out["generic"] = (set(E0), None)
    out["transitive_reduction"] = (transitive_reduction(E0, d), None)
    for tau in params["tau"]: out[f"margin|tau={tau}"] = (prune_ml(E0, Ahat, tau), None)
    for z, r in params["zr"]:
        E, dec = unc_rule(Ahat, E0, sd_fn, z, r); out[f"unc|z={z},r={r}"] = (E, dec)
        n = len(set(E0) - E)
        out[f"weakest_matched|z={z},r={r}"] = (matched(Ahat, E0, n, lambda e: Ahat[e[1], e[0]]), None)
        out[f"marginrank_matched|z={z},r={r}"] = (matched(Ahat, E0, n, lambda e: gap_edge(Ahat, e, E0)[0]), None)
    for tau in params["tau"]:
        n = len(set(E0) - prune_ml(E0, Ahat, tau))
        out[f"weakest_matched_tau|tau={tau}"] = (matched(Ahat, E0, n, lambda e: Ahat[e[1], e[0]]), None)
    for name, (E, dec) in out.items():
        s = score(E, ess, reach, E0, dec); recs.append(dict(label, method=name, fixture=fx["root"], **s))
    return out, ess, reach

def edge_table(fx, Ahat, E0, out, ess, label, edge_recs):
    for e in sorted(E0):
        gaph, _ = gap_edge(Ahat, e, E0)
        row = dict(label, fixture=fx["root"], stratum=fx["stratum"], variant=fx["variant"], parent=e[0], child=e[1], is_target=int(e == fx["target"]),
                   truth="essential" if e in ess else "non_essential", A_hat=float(Ahat[e[1], e[0]]), log_gap=None if not np.isfinite(gaph) else gaph)
        for name, (E, dec) in out.items():
            if name.startswith(("generic", "transitive", "unc|")) or name.startswith("margin|"):
                row[name] = ("abstain" if dec is not None and dec.get(e) == "abstain" else ("retain" if e in E else "remove"))
        edge_recs.append(row)

def fixtures(cohort):
    base = 30100 if cohort == "dev" else 31000
    role = "dev_motif" if cohort == "dev" else "dev_challenge_motif"; rid = [base + t for t in range(48)]; ids.assert_role(role, rid)
    return [make_fixture(base + t, STRATA[t // 12], VARIANTS[t % 12]) for t in range(48)]

def bootstrap_sd_fn(Abs):
    def f(e, E):
        gs = [gap_edge(Ab, e, E)[0] for Ab in Abs]; gs = [g for g in gs if np.isfinite(g)]
        if len(gs) >= 3: return float(np.std(gs, ddof=1))
        return 1e9 if LEGACY_SD else float("nan")   # legacy: huge sd => g<=r*sd => REMOVAL for any r>0 (bug). fixed: NaN => abstain+retain in unc_rule
    return f

def stage_inputs(fx, stage, sigma=None, k=None, rep=0, n=3000, B=15):
    A = fx["A"]; d = A.shape[0]
    if stage == "exact": return A, set(truth(A)[0]), (lambda e, E: 0.0), "exact"
    if stage == "noisy":
        rn = ids.stream(fx["root"], "noise", repeat=int(sigma * 1000) * 10 + rep)
        Ah = np.where(A > 0, A * np.exp(sigma * rn.standard_normal(A.shape)), 0.0)
        return Ah, set(truth(A)[0]), (lambda e, E: 2.0 * sigma), f"sigma={sigma}"
    rn = ids.stream(fx["root"], "noise", repeat=1000 + k * 10 + rep); X = FL.sample_from_A(A, n, rn)
    ko, ka = int(2.5 * k), k
    _, Ah, _ = FL.pipeline(X, k_order=ko, k_A=ka, delta=0.1)
    E0 = {(j, i) for i in range(d) for j in range(d) if i != j and Ah[i, j] > 0.1}
    rb = ids.stream(fx["root"], "bootstrap", repeat=k * 10 + rep); Abs = []
    for b in range(B):
        idx = rb.integers(0, n, n); Abs.append(FL.pipeline(X[idx], k_order=ko, k_A=ka, delta=0.1)[1])
    return Ah, E0, bootstrap_sd_fn(Abs), f"k={k}"

def main():
    grid = dict(tau=[0.0, 0.05, 0.1, 0.2, 0.3], zr=[(z, r) for z in (2, 3, 4) for r in (0.0, 0.5, 1.0) if r < z])
    settings = [("exact", None, None, 0)] + [("noisy", s, None, rep) for s in (0.02, 0.05, 0.10) for rep in range(3)] + [("sampled", None, k, 0) for k in (60, 180)]
    allrecs, alledges = {}, {}
    for cohort in ("dev", "challenge"):
        recs, edge_recs = [], []; fxs = fixtures(cohort); c0 = len(COUNT)
        for fx in fxs:
            for (stage, sg, k, rep) in settings:
                Ah, E0, sdf, setting = stage_inputs(fx, stage, sigma=sg, k=k, rep=rep)
                label = dict(cohort=cohort, stage=stage, setting=setting, rep=rep, stratum=fx["stratum"], variant=fx["variant"])
                out, ess, reach = run_methods(fx, Ah, E0, sdf, grid, label, recs, edge_recs)
                edge_table(fx, Ah, E0, out, ess, label, edge_recs)
        allrecs[cohort] = pd.DataFrame(recs); alledges[cohort] = pd.DataFrame(edge_recs)
        allrecs[cohort].to_csv(OUT + f"path_motif_fixture_scores_{cohort}.csv", index=False)
        alledges[cohort].to_csv(OUT + f"path_motif_per_edge_{cohort}.csv", index=False)
        ev = pd.DataFrame(COUNT[c0:], columns=["z", "r", "gap_finite", "event"]); ev.groupby(["z", "r", "gap_finite", "event"]).size().rename("n_edge_decisions").reset_index().to_csv(OUT + f"unavailable_band_events_{cohort}.csv", index=False)
        print(cohort, "done", len(recs), "rows; unavailable-band decisions:", len(ev), flush=True)
    return allrecs, alledges

if __name__ == "__main__":
    main()
