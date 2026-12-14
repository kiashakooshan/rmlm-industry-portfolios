"""v6_common.py - shared helpers for the V6 pilot (corrected truth, metrics, cycle check, greedy DAG projection)."""
import numpy as np
from rmlm.fast_lib import hard_threshold_dag, reach_edges
TRUTH_DELTA = 1e-9

def edge_set(M, thr):
    d = M.shape[0]; return {(j, i) for j in range(d) for i in range(d) if j != i and M[j, i] >= thr}
def is_acyclic(edges, d):
    adj = {v: [] for v in range(d)}; indeg = [0] * d
    for (j, i) in edges: adj[j].append(i); indeg[i] += 1
    st = [v for v in range(d) if indeg[v] == 0]; seen = 0
    while st:
        v = st.pop(); seen += 1
        for w in adj[v]:
            indeg[w] -= 1
            if indeg[w] == 0: st.append(w)
    return seen == d
def greedy_dag(M, thr):
    """deterministic projection: insert edges by decreasing score (ties by index) when score >= thr and no cycle is created."""
    d = M.shape[0]; cand = sorted(((M[j, i], -j, -i) for j in range(d) for i in range(d) if j != i and M[j, i] >= thr), reverse=True); reach = np.eye(d, dtype=bool); out = set()
    for s, nj, ni in cand:
        j, i = -nj, -ni
        if reach[i, j]: continue                  # i already reaches j -> adding j->i would close a cycle
        out.add((j, i)); anc = reach[:, j]; desc = reach[i, :]; reach[np.ix_(anc, desc)] = True
    return out
def prf_shd(pred, truth):
    pred, truth = set(pred), set(truth); tp = len(pred & truth); P = tp / len(pred) if pred else 0.0; R = tp / len(truth) if truth else 0.0; F = 2 * P * R / (P + R) if tp else 0.0; return P, R, F, len(pred ^ truth)
def ap_scores(M, truth, d):
    """LEGACY TIE HANDLING (stable argsort splits ties by matrix index; inflates tie-heavy frequency baselines). Kept ONLY to reproduce archived V6 numbers; new evaluations must use ap_scores_tieaware. directed and skeleton average precision of a score matrix M[j,i] (j->i)"""
    off = ~np.eye(d, dtype=bool); y = np.zeros((d, d), bool)
    for (j, i) in truth: y[j, i] = True
    def ap(s, yy):
        o = np.argsort(-s, kind="stable"); yy = yy[o]; tp = np.cumsum(yy); return float((tp[yy] / (np.arange(len(yy))[yy] + 1)).mean()) if yy.any() else np.nan
    dap = ap(M[off], y[off]); iu = np.triu_indices(d, 1); sk = np.maximum(M, M.T)[iu]; ys = (y | y.T)[iu]; return dap, ap(sk, ys)
def ap_scores_tieaware(M, truth, d):
    """V6.2 maintenance: tie-aware directed and skeleton (max-aggregated) AP via the shared library v62_metrics (does not change legacy ap_scores)."""
    import v62_metrics as VM
    y = np.zeros((d, d), bool)
    for (j, i) in truth: y[j, i] = True
    return VM.directed_ap(M, y), VM.skeleton_ap(M, y, "max")
