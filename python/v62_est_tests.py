"""v62_est_tests.py - ESTIMATOR_REFERENCE_TESTS.csv and PERMUTATION_TESTS.csv.
Part 1: 12 small deterministic fixtures (roots 30000-30011, role dev_motif): (a) oracle-scaling algebra check of RefPhi (exact population scalings must give back the true generations and A),
        (b) coupled column permutations for Fast-Phi, canonical-order diagnostic and RefPhi-candidate (intermediate matrices compared after inverse permutation), (c) row-permutation invariance, (d) exchangeable/duplicate-column ties.
Part 2: the same coupled-permutation test on 20 existing development graphs (pool 10000-10019) with IDENTICAL bootstrap row indices, first diverging stage recorded.
Part 3: Fast-Phi vs RefPhi differences (groups, A, margins, selected edges) on the same 20 graphs.  NO claim of equivalence to the authors' R code is made anywhere."""
import os, json, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score
import rmlm.fast_lib as FL
import v61_canon as CAN
import v62_phi as RP, v62_ids as I
from v5_bench import margin_matrix
from consensus_order import mbb
from v61_gen import gen_ml, OUT
O = "../results/v62"; os.makedirs(O, exist_ok=True)
TOL = 1e-9
def fixture_C(name, d, edges, diag=1.0):
    C = np.zeros((d, d)); np.fill_diagonal(C, diag)
    for (child, parent, w) in edges: assert parent > child; C[child, parent] = w          # parents have the larger index (simulator convention)
    return C
FIX = {   # name: (d, [(child, parent, weight)])
 "chain5": (5, [(0, 1, .7), (1, 2, .7), (2, 3, .7), (3, 4, .7)]), "fork_siblings": (5, [(0, 4, .8), (1, 4, .8), (2, 4, .8), (3, 4, .8)]), "collider": (4, [(0, 2, .8), (0, 3, .8), (1, 2, .3)]),
 "diamond": (4, [(0, 1, .7), (0, 2, .7), (1, 3, .8), (2, 3, .8)]), "independent6": (6, []), "two_chains": (6, [(0, 1, .8), (1, 2, .8), (3, 4, .8), (4, 5, .8)]),
 "shortcut_redundant": (3, [(0, 1, .8), (1, 2, .8), (0, 2, .64)]), "shortcut_essential": (3, [(0, 1, .6), (1, 2, .6), (0, 2, 1.2)]), "star_factor": (6, [(i, 5, .9) for i in range(5)]),
 "near_tied_sources": (4, [(0, 2, .7), (1, 3, .7 + 1e-7)]), "weak_edge_siblings": (4, [(0, 3, .9), (1, 3, .9), (0, 1, .05)]), "long_plus_competing": (6, [(0, 1, .8), (1, 2, .8), (2, 3, .8), (0, 3, .3), (3, 4, .6), (0, 5, .5)])}
def pipelines():
    """name -> function(X, k1, k2) -> dict(F=frechet, groups=list of sets, A, M=margin, edges)"""
    def fast(X, k1, k2, mode=None):
        CAN.MODE[0] = mode; F = FL.to_frechet(X); e, A, g = FL.pipeline(X, 1.3, 0.1, k1, k2, 0.1); return dict(F=F, groups=[frozenset(x) for x in g], A=A, M=margin_matrix(A)[0], edges=set(e), X=F)
    def ref(X, k1, k2):
        e, A, g, F = RP.pipeline(X, 1.3, 0.1, k1, k2, 0.1); return dict(F=F, groups=[frozenset(x) for x in g], A=A, M=margin_matrix(A)[0], edges=set(e), X=F)
    return {"fast_phi": lambda X, k1, k2: fast(X, k1, k2, None), "canonical_asc_diag": lambda X, k1, k2: fast(X, k1, k2, "asc"), "ref_candidate": ref}
def unperm_mat(M, p):
    out = np.zeros_like(M); out[np.ix_(p, p)] = M; return out
def compare(r0, rp, p):
    """r0: original labelling, rp: permuted data (new index a = old node p[a]); everything mapped back to original labels."""
    d = len(p); Fp = np.zeros_like(r0["F"]); Fp[:, p] = rp["F"]; ed = {(int(p[a]), int(p[b])) for (a, b) in rp["edges"]}; gp = [frozenset(int(p[v]) for v in g) for g in rp["groups"]]
    dF = float(np.abs(Fp - r0["F"]).max()); dA = float(np.abs(unperm_mat(rp["A"], p) - r0["A"]).max()); dM = float(np.abs(unperm_mat(rp["M"], p) - r0["M"]).max()); same_g = set(gp) == set(r0["groups"]) and len(gp) == len(r0["groups"]); same_e = ed == r0["edges"]
    stage = "none" if (same_g and same_e and dA < TOL and dM < TOL and dF < TOL) else ("frechet" if dF >= TOL else "groups" if not same_g else "A" if dA >= TOL else "margin" if dM >= TOL else "edges")
    return dict(max_abs_dFrechet=dF, groups_equal=bool(same_g), max_abs_dA=dA, max_abs_dMargin=dM, edges_equal=bool(same_e), n_edges_changed=len(ed ^ r0["edges"]), n_edges=len(r0["edges"]), first_diverging_stage=stage, passed=bool(stage == "none"))
def part1():
    rows = []; P = pipelines(); n = 4000
    for k, (name, (d, edges)) in enumerate(FIX.items()):
        root = 30000 + k; I.assert_role("dev_motif", [root]); C = fixture_C(name, d, edges); A = FL.A_from_C(C); X = FL.sample_from_A(A, n, I.stream(root, "noise")); k1, k2 = int(.11 * n), int(.04 * n)
        gens_true = {}                                                         # true generation = longest path from a source (sources first)
        order = list(range(d - 1, -1, -1)); depth = np.zeros(d, int)
        for i in order:
            for j in range(d):
                if i != j and C[i, j] > 0: depth[i] = max(depth[i], depth[j] + 1)
        true_groups = {frozenset(np.where(depth == t)[0].tolist()) for t in range(depth.max() + 1)}
        # (a) oracle scalings -> RefPhi algebra must return the truth exactly
        sig = RP.make_sigma_exact(A); g = RP.algorithm1(sig, d); Ah = RP.algorithm2(sig, d, g)
        rows.append(dict(fixture=name, estimator="ref_candidate(oracle scalings)", check="groups == true generations", value=float(set(frozenset(x) for x in g) == true_groups), tol="exact", passed=bool(set(frozenset(x) for x in g) == true_groups), note="paper eq.(17),(19)-(21) algebra with exact sigma"))
        rows.append(dict(fixture=name, estimator="ref_candidate(oracle scalings)", check="max|A_hat^2 - A^2|", value=float(np.abs(Ah ** 2 - A ** 2).max()), tol=TOL, passed=bool(np.abs(Ah ** 2 - A ** 2).max() < TOL), note="compared on the squared scale: sqrt amplifies a 1e-16 error at a zero entry to 1e-8 (sqrt(1e-16)); max|A_hat-A| = %.2e" % np.abs(Ah - A).max()))
        # (b) coupled column permutations (3 per fixture)
        for est, fn in P.items():
            r0 = fn(X, k1, k2)
            for rr in range(3):
                p = I.stream(root, "permutation", rr).permutation(d); c = compare(r0, fn(X[:, p], k1, k2), p)
                for chk in ("max_abs_dFrechet", "groups_equal", "max_abs_dA", "max_abs_dMargin", "edges_equal"):
                    rows.append(dict(fixture=name, estimator=est, check=f"coupled column permutation #{rr}: {chk}", value=float(c[chk]), tol=(TOL if chk.startswith("max") else "exact"), passed=(bool(c[chk] < TOL) if chk.startswith("max") else bool(c[chk])), note=f"first diverging stage: {c['first_diverging_stage']}"))
        # (c) row permutation invariance (ref candidate and fast)
        rp = I.stream(root, "split").permutation(n)
        for est, fn in P.items():
            r0 = fn(X, k1, k2); r1 = fn(X[rp], k1, k2); rows.append(dict(fixture=name, estimator=est, check="row permutation: max|dA|", value=float(np.abs(r0["A"] - r1["A"]).max()), tol=TOL, passed=bool(np.abs(r0["A"] - r1["A"]).max() < TOL and set(r0["groups"]) == set(r1["groups"])), note=""))
        # (d) selection alone: hard_threshold_dag must commute with relabelling when A is relabelled
        p = I.stream(root, "permutation", 9).permutation(d); e0 = FL.hard_threshold_dag(A, 0.1); e1 = FL.hard_threshold_dag(unperm_mat(A, np.argsort(p)), 0.1) if False else FL.hard_threshold_dag(A[np.ix_(p, p)], 0.1); back = {(int(p[a]), int(p[b])) for (a, b) in e1}
        rows.append(dict(fixture=name, estimator="graph selection (hard_threshold_dag)", check="selection commutes with relabelling", value=float(back == e0), tol="exact", passed=bool(back == e0), note="same A, relabelled"))
    # (e) exchangeable / duplicated columns: identical columns must be put in the same generation and receive symmetric treatment
    n = 4000; X = FL.sample_from_A(FL.A_from_C(fixture_C("x", 3, [(0, 2, .8)])), n, I.stream(30050, "noise")); Xd = np.column_stack([X, X[:, 1]])      # column 3 duplicates column 1
    for est, fn in P.items():
        r = fn(Xd, int(.11 * n), int(.04 * n)); same_gen = any({1, 3} <= set(g) for g in r["groups"]); sym = bool(abs(r["A"][0, 1] - r["A"][0, 3]) < TOL) if True else False
        rows.append(dict(fixture="duplicate_column", estimator=est, check="identical columns share a generation", value=float(same_gen), tol="exact", passed=same_gen, note="no causal relation may be asserted between identical columns"))
        rows.append(dict(fixture="duplicate_column", estimator=est, check="identical columns receive identical coefficients toward a common child (A[0,1]==A[0,3])", value=float(abs(r["A"][0, 1] - r["A"][0, 3])), tol=TOL, passed=sym, note=""))
    return rows
def part2_job(args):
    gid, est = args; P = pipelines(); fn = P[est]; s = json.loads(str(np.load(f"{OUT}/pool_{gid}.npz", allow_pickle=True)["meta"])); X = gen_ml(s)[0]; n, d = X.shape; k1, k2 = int(.11 * n), int(.04 * n); p = I.stream(30100 + gid - 10000, "permutation").permutation(d); rows = []
    runs = [("full_data", np.arange(n))] + [(f"bootstrap{b}", mbb(np.arange(n)[:, None].astype(float), 20, I.stream(30100 + gid - 10000, "bootstrap", b))[:, 0].astype(int)) for b in range(3)]
    for rn, idx in runs:
        r0 = fn(X[idx], k1, k2); rp = fn(X[idx][:, p], k1, k2); c = compare(r0, rp, p)
        if est != "ref_candidate":                                    # isolate the stage of first divergence for the fast family
            Fo = FL.to_frechet(X[idx]); Fp = FL.to_frechet(X[idx][:, p]); R0 = np.linalg.norm(Fo, axis=1); R1 = np.linalg.norm(Fp, axis=1); t0 = set(np.argsort(-R0)[:k1]); t1 = set(np.argsort(-R1)[:k1]); c.update(radius_max_abs_diff=float(np.abs(R0 - R1).max()), topk_row_set_equal=bool(t0 == t1))
        rows.append(dict(graph=f"pool_{gid}", estimator=est, run=rn, **c))
    return rows
def part3_job(gid):
    s = json.loads(str(np.load(f"{OUT}/pool_{gid}.npz", allow_pickle=True)["meta"])); X, T, an, ext, ok = gen_ml(s); n, d = X.shape; k1, k2 = int(.11 * n), int(.04 * n); P = pipelines(); a = P["fast_phi"](X, k1, k2); b = P["ref_candidate"](X, k1, k2)
    lab = lambda g: np.array([[t for t, gg in enumerate(g) if v in gg][0] for v in range(d)]); tpf = len(a["edges"] & T); tpr = len(b["edges"] & T)
    return dict(graph=f"pool_{gid}", n_gen_fast=len(a["groups"]), n_gen_ref=len(b["groups"]), generation_ARI=adjusted_rand_score(lab(a["groups"]), lab(b["groups"])), mean_abs_dA=float(np.abs(a["A"] - b["A"]).mean()), A_corr=float(np.corrcoef(a["A"].ravel(), b["A"].ravel())[0, 1]),
                margin_corr=float(np.corrcoef(a["M"].ravel(), b["M"].ravel())[0, 1]), edges_fast=len(a["edges"]), edges_ref=len(b["edges"]), edge_jaccard=len(a["edges"] & b["edges"]) / max(1, len(a["edges"] | b["edges"])), n_truth=len(T), precision_fast=tpf / max(1, len(a["edges"])), recall_fast=tpf / len(T), precision_ref=tpr / max(1, len(b["edges"])), recall_ref=tpr / len(T))
if __name__ == "__main__":
    rows1 = part1(); T1 = pd.DataFrame(rows1); gids = list(range(10000, 10020))
    with Pool(2) as P_:
        r2 = [r for rr in P_.map(part2_job, [(g, e) for g in gids for e in ("fast_phi", "canonical_asc_diag", "ref_candidate")]) for r in rr]; r3 = P_.map(part3_job, gids)
    T2 = pd.DataFrame(r2); T3 = pd.DataFrame(r3); T2.to_csv(f"{O}/PERMUTATION_TESTS.csv", index=False); T3.to_csv(f"{O}/fast_vs_ref_20_dev_graphs.csv", index=False)
    T1.to_csv(f"{O}/ESTIMATOR_REFERENCE_TESTS.csv", index=False); pd.set_option("display.width", 250)
    print(T1.groupby("estimator").passed.agg(["mean", "sum", "count"])); print(T1[~T1.passed].groupby(["estimator", "check"]).size().head(40))
    print(T2.groupby("estimator")[["passed", "groups_equal", "edges_equal"]].mean()); print(T2.groupby("estimator")[["max_abs_dFrechet", "max_abs_dA", "max_abs_dMargin", "n_edges_changed"]].agg(["mean", "max"]).round(6)); print(T2.groupby(["estimator", "first_diverging_stage"]).size())
    print(T3.describe().round(3).T[["mean", "min", "max"]])
