"""v62_metrics.py - ONE shared, tie-aware metric library for V6.2 (replaces the stable-argsort `ap1` of V6/V6.1 for all V6.2 call sites; historical code is untouched).
average_precision: AP = sum_k (R_k - R_{k-1}) P_k evaluated at the DISTINCT score thresholds (identical definition to sklearn.metrics.average_precision_score); tied scores are one threshold, so the
result does not depend on the order of tied items (the legacy implementation split ties by edge index, which rewarded/penalised arbitrary index order)."""
import numpy as np
def average_precision(score, y, mask=None):
    s = np.asarray(score, float); y = np.asarray(y).astype(bool)
    if mask is not None: m = np.asarray(mask).astype(bool); s, y = s[m], y[m]
    if s.size == 0 or not y.any(): return float("nan")
    o = np.argsort(-s, kind="mergesort"); s, y = s[o], y[o]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]          # last index of each distinct score
    tp = np.cumsum(y)[last]; n = last + 1; prec = tp / n; rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
def offdiag(d): return ~np.eye(d, dtype=bool)
def directed_ap(M, Y, mask=None):
    """M, Y: (d,d) score / boolean label matrices indexed [parent j, child i]; diagonal excluded; optional extra (d,d) mask."""
    d = M.shape[0]; m = offdiag(d) if mask is None else (offdiag(d) & np.asarray(mask).astype(bool)); return average_precision(M[m], np.asarray(Y)[m])
def skeleton_ap(M, Y, agg="max"):
    """unordered pairs i<j: score = max (default, OR-like) or mean of the two directions; label = OR of the two directions."""
    d = M.shape[0]; iu = np.triu_indices(d, 1); Y = np.asarray(Y).astype(bool)
    s = np.maximum(M, M.T)[iu] if agg == "max" else 0.5 * (M + M.T)[iu]; return average_precision(s, (Y | Y.T)[iu])
def path_closure_scores(M):
    """target-specific ANCESTOR score: max over directed paths of the product of edge scores (max-product closure, Floyd-Warshall)."""
    C = np.array(M, float); d = C.shape[0]; np.fill_diagonal(C, 0)
    for k in range(d): C = np.maximum(C, np.outer(C[:, k], C[k, :]))
    np.fill_diagonal(C, 0); return C
def ancestor_ap(M, Yanc, use_closure=False):
    """ancestor AP. use_closure=False scores the direct-edge scores themselves (as V6/V6.1 did); True uses the max-product path closure."""
    return directed_ap(path_closure_scores(M) if use_closure else M, Yanc)
def vec_ap(score_vec, y_vec):
    """AP over already-flattened off-diagonal ordered pairs (the stored V6.1 layout)."""
    return average_precision(score_vec, y_vec)
