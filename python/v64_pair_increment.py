"""v64_pair_increment.py - V6.4 bounded coherent-coefficient candidate (PROPOSED, not established novelty; NOT the author's Algorithm 2).

Common global angular sample, nonnegative pair-increment estimator on FIXED causal generation sets (no within-generation order is read anywhere).
Matrix convention: B[i, j] = squared influence of source innovation j on child i (child row, source column); edge tuples (source, child).
Population statement (valid complete generations, nonnegative RMLM coefficient matrix A, positive innovation diagonals, column diagonal dominance A[j,j] >= A[i,j]):
 with atoms Q[l, v] = A[v, l]^2, B recovers A^2 exactly (tests: oracle recovery; an invalid all-in-one generation is a counterexample).
It does NOT identify a confounded/additive model, does NOT guarantee positive diagonals, unit row mass, max-linear closure, or correct groups.
Undefined diagonal / row / path / unsupported coefficient is NEVER treated as a known zero or an absent edge: it is reported and the incident pairs abstain."""
from __future__ import annotations
import time
import numpy as np

DIAG_FLOOR = 1e-6          # frozen guard constants (not tuned on truth)
ROW_FLOOR = 1e-12
BOUNDARY_BAND = 1e-10


def _lsum(x, axis=None):
    return np.asarray(np.sum(np.asarray(x, dtype=np.longdouble), axis=axis), dtype=float)


def angular_sample(F, k):
    """Global radius sample incl. ties at the kth cutoff; Q[l,v] = F_lv^2 / sum_m F_lm^2; w_l = d / actual_count. Independent of any node subset T."""
    F = np.asarray(F, float); n, d = F.shape
    if not 1 <= int(k) <= n: raise ValueError("k must be in 1..n")
    Q2 = F ** 2
    R2 = _lsum(np.sort(Q2, axis=1), axis=1)               # sorted sum of squares: invariant to node order
    thr = np.sort(R2)[-int(k)]
    idx = np.flatnonzero(R2 >= thr)
    Q = Q2[idx] / R2[idx, None]
    w = np.full(len(idx), d / len(idx))
    return Q, w, idx, float(thr)


def validate_groups(groups, d):
    groups = [sorted(int(v) for v in g) for g in groups if len(g) > 0]
    flat = [v for g in groups for v in g]
    if sorted(flat) != list(range(d)): raise ValueError("groups must partition all nodes exactly once (source-first generation sets)")
    return groups


def pair_increment(Q, w, groups):
    """B[i,i] = S(P_t u {i}) - S(P_t) ; B[i,j] (j in earlier group u) = sum_l w_l min((Q_li-M_l)_+,(Q_lj-M_l)_+), M = max over T_j = P_u u (G_u \\ {j}). Other entries are exactly 0 (not estimated)."""
    L, d = Q.shape; groups = validate_groups(groups, d); B = np.zeros((d, d))
    prev_max = np.zeros(L)                                  # max over all earlier-generation nodes
    later_nodes_of = {}
    for t, G in enumerate(groups): later_nodes_of[t] = [v for g in groups[t + 1:] for v in g]
    for t, G in enumerate(groups):
        for i in G:
            B[i, i] = _lsum(w * np.maximum(Q[:, i] - prev_max, 0.0))
        later = later_nodes_of[t]
        if later:
            for j in G:
                others = [v for v in G if v != j]
                M = np.maximum(prev_max, Q[:, others].max(axis=1)) if others else prev_max
                Dj = np.maximum(Q[:, j] - M, 0.0)
                for i in later:
                    B[i, j] = _lsum(w * np.minimum(np.maximum(Q[:, i] - M, 0.0), Dj))
        prev_max = np.maximum(prev_max, Q[:, G].max(axis=1))
    return B


def normalise_rows(B):
    """sqrt of the (already nonnegative) squares; rows with no positive mass are UNRESOLVED (returned as NaN rows), never as 'no parents'."""
    A0 = np.sqrt(np.maximum(B, 0.0)); norms = np.sqrt(_lsum(A0 ** 2, axis=1)); ok = norms > ROW_FLOOR
    A = np.full_like(A0, np.nan); A[ok] = A0[ok] / norms[ok, None]
    return A, ~ok


def closure_diagnostics(A, floor=DIAG_FLOOR):
    """Max-linear coefficient closure A[i,j] >= A[i,k]A[k,j]/A[k,k]; undefined states are counted, not skipped silently."""
    d = len(A); viol = 0.0; n_viol = 0; undefined = 0; checked = 0
    for i in range(d):
        for j in range(d):
            if i == j: continue
            for k in range(d):
                if k in (i, j): continue
                p = A[i, k] * A[k, j]
                if not np.isfinite(p): undefined += 1; continue
                if p <= 0: continue
                if not np.isfinite(A[k, k]) or A[k, k] <= floor: undefined += 1; continue
                checked += 1; r = p / A[k, k] - (A[i, j] if np.isfinite(A[i, j]) else 0.0)
                if r > 1e-9: viol = max(viol, r); n_viol += 1
    colmax_off = np.where(np.isfinite(A), A, 0.0) - np.diag(np.diag(np.where(np.isfinite(A), A, 0.0)))
    dd = np.diag(np.where(np.isfinite(A), A, 0.0)); diag_dom_viol = int(np.sum(colmax_off.max(axis=0) > dd + 1e-12))
    return dict(closure_max_violation=viol, closure_n_violations=n_viol, closure_undefined_triples=undefined, closure_checked_triples=checked, column_diag_dominance_violations=diag_dom_viol)


def margins(A, delta):
    """H[i,j] = max_k A_ik A_kj / A_kk over defined terms; edge (j,i) iff H + delta < A (reference rule). Undefined terms flagged by the guard, not dropped."""
    d = len(A); H = np.zeros((d, d)); edges = set()
    Af = np.where(np.isfinite(A), A, 0.0)
    for i in range(d):
        for j in range(d):
            if i == j: continue
            best = 0.0
            for k in range(d):
                if k in (i, j): continue
                p = Af[i, k] * Af[k, j]
                if p > 0 and Af[k, k] > 0: best = max(best, p / Af[k, k])
            H[i, j] = best
            if best + delta < Af[i, j]: edges.add((j, i))
    return H, edges


def guard_mask(A, unresolved_rows, H, delta, diag_floor=DIAG_FLOOR, band=BOUNDARY_BAND):
    """uncertain[i,j]=True -> that ordered pair abstains: incident to an unresolved row / small diagonal, supported by a path through a node with small diagonal or unresolved row, or at the threshold boundary.
    A conservative diagnostic mask, NOT a statistical guarantee and NOT a full check of group/closure errors."""
    d = len(A); Af = np.where(np.isfinite(A), A, 0.0); bad = unresolved_rows | (np.diag(Af) <= diag_floor)
    unc = bad[:, None] | bad[None, :]
    for m in np.flatnonzero(bad): unc |= (Af[:, m, None] * Af[m, None, :]) > 0
    unc |= (np.abs(Af - H - delta) <= band * np.maximum(1.0, np.maximum(np.abs(Af), np.abs(H))))
    np.fill_diagonal(unc, False); return unc


def run(F, k, groups, delta=0.1):
    """Full candidate output for a Fréchet-transformed matrix F (n x d) and fixed generation sets."""
    t0 = time.perf_counter(); Q, w, idx, thr = angular_sample(F, k); B = pair_increment(Q, w, groups); A, unres = normalise_rows(B)
    H, edges = margins(A, delta); unc = guard_mask(A, unres, H, delta); d = len(A)
    guarded = {(j, i) for (j, i) in edges if not unc[i, j]}
    diag = np.diag(np.where(np.isfinite(A), A, 0.0)); diagB = np.diag(B)
    out = dict(B=B, A=A, H=H, unresolved_rows=unres, uncertain=unc, edges_raw=edges, edges_guarded=guarded, n_tail=len(idx), weights_sum=float(w.sum()), threshold=thr,
               n_zero_B_diag=int(np.sum(diagB <= 0)), n_small_A_diag=int(np.sum(diag <= DIAG_FLOOR)), n_unresolved_rows=int(unres.sum()), n_negative_B=int(np.sum(B < 0)),
               coverage=1.0 - unc.sum() / (d * (d - 1)), runtime_seconds=time.perf_counter() - t0)
    out.update(closure_diagnostics(A)); return out


def margin_ap_abstain_last(score, y, abstain):
    """Full-pair (off-diagonal) tie-aware AP of margin scores; abstained pairs are ranked after every non-abstained pair (tied among themselves). Shared grouped AP from v62_metrics."""
    import v62_metrics as VM
    s = np.where(np.isfinite(score), score, -np.inf).astype(float).copy(); a = np.asarray(abstain, bool)
    finite_min = np.min(s[~a & np.isfinite(s)]) if (~a & np.isfinite(s)).any() else 0.0
    s[a] = finite_min - 1.0; s[~np.isfinite(s)] = finite_min - 2.0
    return VM.directed_ap(s, np.asarray(y, bool))
