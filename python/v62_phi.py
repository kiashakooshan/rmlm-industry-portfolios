"""v62_phi.py - RefPhi-candidate: a separately named, PAPER-TEXT-aligned and node-order-free implementation of the RMLM estimator (Klüppelberg & Krali 2025, Sections 4, 5, 7). Historical Fast-Phi (rmlm/fast_lib.py) is NOT modified.
Implemented from the paper text only. NOT validated against the authors' R code (unavailable here); equivalence is NOT claimed. UNVERIFIED choices are listed in UNVERIFIED below.
Differences from Fast-Phi: (1) equal-loss ranks, eq.(29): U = (1/(n+1)) #{X_j <= X_l} (ties share one rank) instead of argsort-argsort (ties split by row index);
(2) LOCAL scaling radii: sigma^2 of a max-projection of a subvector uses the angular measure of THAT subvector (radius = Euclidean norm of the involved components, top-k radii of the subvector, factor p = #components), not the radius of the full vector;
(3) Algorithm 1 generations are SETS (no within-generation order is ever used or created);
(4) Algorithm 2 is generation-aware: same-generation coefficients are exactly zero and are never estimated; each coefficient of a_i. on an ancestor j in generation u is recovered from the cut S_j = (all nodes in generations before u) U (G_u minus {j}) -- the same identity as eq.(20) but without choosing an order inside a generation;
(5) clipping A^2 at 0, square root, row normalisation to unit norm (Sec. 7.1)."""
import numpy as np
from scipy.stats import rankdata
UNVERIFIED = ["tail count k for LOCAL subvector radii (same k as the full vector assumed)", "radius of weighted max M_{i,aj,aO}: radius taken from the UNWEIGHTED involved components (weights only inside the max)",
              "whether the reference clips/normalises exactly as here before the delta threshold", "whether the reference averages or orders nodes inside a generation in Algorithm 2 (here: order-free cuts)", "tie handling in the radius top-k selection (here: stable by row index)"]
def frechet_equal_loss(X, alpha=2.0):
    n, d = X.shape; U = np.empty((n, d))
    for i in range(d): U[:, i] = rankdata(X[:, i], method="max") / (n + 1)          # #{X_j <= X_l}/(n+1): equal values share one rank
    return (-np.log(U)) ** (-1.0 / alpha)
def sq_sum(Z):
    """order-free row-wise sum of squares (sorted before summing -> identical under column permutation)."""
    return np.sort(Z * Z, axis=1).sum(axis=1)
def make_sigma(F, k):
    """sigma^2 of the max-projection max_s w_s X_s over `nodes`, local radius / angular measure of the subvector."""
    n = F.shape[0]
    def sig(nodes, w=None):
        nodes = list(nodes); Z = F[:, nodes]; R2 = sq_sum(Z); idx = np.argsort(-R2, kind="stable")[:k]
        f = (Z * (1.0 if w is None else np.asarray(w)[None, :])).max(axis=1); p = len(nodes)
        return float(p * np.mean(f[idx] ** 2 / R2[idx]))
    return sig
def make_sigma_exact(A):
    """population scaling of a max-projection of a RMLM with standardised coefficient matrix A: sigma^2 = sum_k (max_s w_s A_sk)^2 (paper Prop. 1)."""
    def sig(nodes, w=None):
        W = np.ones(len(nodes)) if w is None else np.asarray(w, float); return float(np.sum(np.max(W[:, None] * A[list(nodes), :], axis=0) ** 2))
    return sig
def select_generation(col_min, eps):
    m = max(col_min.values()); thr = eps * abs(m); return [j for j, v in col_min.items() if abs(v - m) <= thr + 1e-15 or v >= m - thr]
def algorithm1(sig, d, a=1.3, eps=0.1, trace=None):
    """Algorithm 1 (paper): Delta_O entries (17); delta_O = colmin_V - max colmin_{O^c}; generation = {p in O^c : |delta_p| <= eps_O}. Returns a list of generations (SETS; stored sorted only for reporting)."""
    rem, O, gens = list(range(d)), [], []
    while rem:
        if len(rem) == 1: gens.append(list(rem)); break
        col_min = {}
        for j in rem:
            best = np.inf; Oj = O
            for i in rem:
                if i == j: continue
                s1 = sig([i, j] + Oj, [1.0, a] + [a] * len(Oj)); s2 = sig([i, j] + Oj); s3 = sig([j] + Oj)
                best = min(best, s1 - s2 - (a * a - 1) * s3)
            col_min[j] = best
        if trace is not None: trace.append(dict(col_min=dict(col_min)))
        ch = select_generation(col_min, eps); gens.append(sorted(ch)); O += ch; rem = [j for j in rem if j not in ch]
    return gens
def algorithm1_fast(F, k, a=1.3, eps=0.1, trace=None):
    """identical to algorithm1 with the data-driven local sigma, vectorised over i (same arithmetic per element)."""
    n, d = F.shape; rem, O, gens = list(range(d)), [], []
    def topk_sigma(R2, f, p):                                             # R2, f: (n, m)  -> (m,)
        idx = np.argsort(-R2, axis=0, kind="stable")[:k]; r = np.take_along_axis(R2, idx, 0); ff = np.take_along_axis(f, idx, 0); return p * np.mean(ff ** 2 / r, axis=0)
    while rem:
        if len(rem) == 1: gens.append(list(rem)); break
        SO = sq_sum(F[:, O]) if O else np.zeros(n); MO = F[:, O].max(axis=1) if O else np.full(n, -np.inf); col_min = {}
        for j in rem:
            I = [i for i in rem if i != j]; Xi = F[:, I]; Xj = F[:, j][:, None]; R2 = (Xi * Xi + Xj * Xj) + SO[:, None]; p = 2 + len(O)
            MjO = np.maximum(Xj, MO[:, None]) if O else Xj
            s1 = topk_sigma(R2, np.maximum(np.maximum(Xi, a * Xj), a * MO[:, None]) if O else np.maximum(Xi, a * Xj), p); s2 = topk_sigma(R2, np.maximum(Xi, MjO), p)
            R3 = (F[:, j] ** 2 + SO)[:, None]; s3 = topk_sigma(R3, MjO, 1 + len(O))[0]; col_min[j] = float(np.min(s1 - s2 - (a * a - 1) * s3))
        if trace is not None: trace.append(dict(col_min=dict(col_min)))
        ch = select_generation(col_min, eps); gens.append(sorted(ch)); O += ch; rem = [j for j in rem if j not in ch]
    return gens
def algorithm2(sig, d, gens):
    """generation-aware coefficient estimation (see module docstring (4)); returns the estimated STANDARDISED matrix A (rows unit norm), A[i,j]>0: j is an ancestor of i (strictly earlier generation); same-generation entries = 0."""
    A2 = np.zeros((d, d))
    for t, G in enumerate(gens):
        E = [v for g in gens[:t] for v in g]
        for i in G:
            A2[i, i] = max(sig([i] + E) - (sig(E) if E else 0.0), 0.0); mass = A2[i, i]
            for u in range(t - 1, -1, -1):
                Eu = [v for g in gens[:u] for v in g]; bm = 0.0
                for j in gens[u]:
                    S = Eu + [v for v in gens[u] if v != j]; A2[i, j] = max(sig([i] + S) - (sig(S) if S else 0.0) - mass, 0.0); bm += A2[i, j]
                mass += bm
    A = np.sqrt(A2); nr = np.linalg.norm(A, axis=1); nr[nr == 0] = 1.0; return A / nr[:, None]
def pipeline(X, a=1.3, eps=0.1, k1=250, k2=100, delta=0.1, trace=None):
    """RefPhi-candidate: returns (edges{(parent,child)}, A, generations, F)."""
    from rmlm.fast_lib import hard_threshold_dag
    F = frechet_equal_loss(X); gens = algorithm1_fast(F, k1, a, eps, trace); A = algorithm2(make_sigma(F, k2), X.shape[1], gens); return hard_threshold_dag(A, delta), A, gens, F
