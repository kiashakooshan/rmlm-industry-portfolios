"""Finite-sample port of pinned CJS_functions_code.R, plus named research wrappers.

Source SHA-256: 34dd8a01a5d838e46a07d148b4c8b31d926fb58469219c271c8ff24ee803ec83
This is not a claim of equivalence until the exported R fixtures pass. Arrays here
are observations by nodes; A[i,j] is child i / source j. Groups are source-first
and retain the R within-generation ordering. Returned edges are (source, child).
No historical project file is imported or edited. No simulation is performed.
"""
from __future__ import annotations

import time
import math
import numpy as np
from scipy.stats import rankdata


SOURCE_SHA256 = "34dd8a01a5d838e46a07d148b4c8b31d926fb58469219c271c8ff24ee803ec83"


def _sum(x, axis=None):
    # R colSums/sum accumulate in extended precision on the reference platform.
    return np.asarray(np.sum(x, axis=axis, dtype=np.longdouble), dtype=float)


def frechet_reference(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all() or X.shape[0] < 2:
        raise ValueError("X must be a finite observations-by-nodes matrix")
    n = len(X)
    ranks = rankdata(X, method="max", axis=0)
    # Preserve R's ECDF then n/(n+1) multiplication, not a substituted ordinal rank.
    # R applies scalar libm log/pow. NumPy's vectorized approximations can
    # differ by one ulp, which matters for the authentic zero-width grouping
    # boundary. Cache the scalar transform by integer rank without changing
    # the ECDF convention or introducing a comparison tolerance.
    values = np.array([0.0] + [math.pow(-math.log((n/(n+1.0))*(r/n)), -0.5)
                               for r in range(1,n+1)])
    return values[ranks.astype(int)]


def _tail(Z, k, *, radius_ties="include", sort_squares=False):
    if not 1 <= int(k) <= len(Z):
        raise ValueError("k must be between 1 and n")
    Q = np.asarray(Z, float) ** 2
    R2 = _sum(np.sort(Q, axis=1) if sort_squares else Q, axis=1)
    threshold = np.sort(R2)[-int(k)]
    if radius_ties == "include":
        indices = np.flatnonzero(R2 >= threshold)
    elif radius_ties == "topk":
        indices = np.argsort(-R2, kind="stable")[:int(k)]
    else:
        raise ValueError(radius_ties)
    if len(indices) < 2:
        raise ValueError("Pinned R angular routines drop matrix dimensions with one selected tail observation; at least two selected observations required")
    with np.errstate(divide="ignore", invalid="ignore"):
        omega2 = Q[indices] / R2[indices, None]
    return R2, indices, omega2, float(threshold)


def _trace_scale(trace, kind, nodes, Z, k, tail, **extra):
    if trace is None:
        return
    R2, indices, omega2, threshold = tail
    trace.append(dict(kind=kind, nodes=list(nodes), k=int(k), R2=R2.copy(),
                      indices=indices.copy(), omega2=omega2.copy(),
                      threshold=threshold, n_included=int(len(indices)), **extra))


def sigma_coefficient(F, nodes, k, *, trace=None, radius_ties="include",
                      global_radius=False, sort_squares=False):
    """R sigma_M_I: local unweighted radius, ties included, actual-count mean.

    global_radius and topk are explicit ablation departures, never R defaults.
    """
    nodes = list(nodes)
    if not nodes:
        return 0.0
    Z = F[:, nodes]
    if global_radius:
        tail = _tail(F, k, radius_ties=radius_ties, sort_squares=sort_squares)
        R2, indices, _, threshold = tail
        omega2 = Z[indices] ** 2 / R2[indices, None]
        mass = F.shape[1]
        tail = (R2, indices, omega2, threshold)
    else:
        tail = _tail(Z, k, radius_ties=radius_ties, sort_squares=sort_squares)
        mass = len(nodes)
    value = float(mass * _sum(np.max(tail[2], axis=1)) / len(tail[1]))
    _trace_scale(trace, "coefficient_sigma", nodes, Z, k, tail,
                 mass=float(mass), divisor=int(len(tail[1])), value=value)
    return value


def _initial_delta(F, candidate, comparator, k, a, trace=None):
    nodes = [candidate, comparator]
    Z = F[:, nodes]
    t0 = _tail(Z, k)
    t1 = _tail(Z * np.array([a, 1.0]), k)
    # R sigma_M always has mass 2, followed by (1+a^2)/2 outside.
    s0 = float(2.0 * _sum(np.max(t0[2], axis=1)) / k)
    s1 = float(2.0 * _sum(np.max(t1[2], axis=1)) / k)
    value = (1 + a * a) / 2.0 * s1 - s0 - (a * a - 1)
    _trace_scale(trace, "order_initial_unweighted", nodes, Z, k, t0,
                 mass=2.0, divisor=int(k), value=s0)
    _trace_scale(trace, "order_initial_weighted", nodes,
                 Z * np.array([a, 1.0]), k, t1,
                 mass=float(1+a*a), divisor=int(k), value=(1+a*a)/2*s1,
                 delta=float(value), weights=[a, 1.0])
    return float(value)


def _later_delta(F, comparator, candidate, known_sink_first, k, a, trace=None):
    nodes = [comparator, candidate] + list(known_sink_first)
    weights = np.array([1.0] + [a] * (len(nodes) - 1))
    Z = F[:, nodes] * weights
    tail = _tail(Z, k)
    y = tail[2]
    y3 = y / (weights[None, :] ** 2)
    mass = 1.0 + a * a * (len(nodes) - 1)
    ycm = np.max(y3[:, 1:], axis=1)
    s1 = float(mass * _sum(np.max(y, axis=1)) / k)
    s2 = float(mass * _sum(np.maximum(y3[:, 0], ycm)) / k)
    s3 = float(mass * _sum(ycm) / k)
    # Match R line177's left-associated multiplication before division. The
    # algebraically equivalent (a^2-1)*s3 can change an exact-zero score by ulps.
    value = s1 - s2 - (((a * a - 1.0) * mass) * float(_sum(ycm))) / k
    _trace_scale(trace, "order_later_common_weighted", nodes, Z, k, tail,
                 mass=mass, divisor=int(k), s1=s1, s2=s2, s3=s3,
                 value=float(value), weights=weights.tolist())
    return float(value)


def _select(colmin, remaining, eps, tie_band=0.0):
    best = float(np.max(colmin[remaining]))
    band = tie_band * max(1.0, float(np.max(np.abs(colmin[remaining]))))
    selected = [j for j in remaining if abs(colmin[j] - best) <= abs(eps * best) + band]
    # R which returns indices in ascending order, then ascending-score sort.
    selected = sorted(selected, key=lambda j: colmin[j])
    if not selected:
        raise FloatingPointError("R-compatible selection yielded no node")
    return selected, best


def order_reference(F, k, a=1.3, eps=0.1, *, collect_scales=False, tie_band=0.0):
    """Port of R causord_eps_a; returns a dictionary with stages and permutations."""
    F = np.asarray(F, float)
    d = F.shape[1]
    if d < 2:
        raise ValueError("Pinned R causal-order routine requires at least two nodes")
    scale_trace = [] if collect_scales else None
    delta = np.full((d, d), np.inf)
    for candidate in range(d):
        for comparator in range(d):
            if candidate != comparator:
                delta[comparator, candidate] = _initial_delta(
                    F, candidate, comparator, k, a, scale_trace)
    colmin = np.min(delta, axis=0)
    known, best = _select(colmin, list(range(d)), eps, tie_band)
    groups = [known.copy()]
    trace = [dict(generation=0, known_before=[], delta=delta.copy(),
                  col_min=colmin.copy(), best=best,
                  tolerance=abs(eps*best), tie_band=tie_band,
                  chosen=known.copy())]
    while len(known) <= d - 2:
        remaining = [j for j in range(d) if j not in known]
        delta = np.full((d, d), np.inf)
        for comparator in remaining:
            for candidate in remaining:
                if candidate != comparator:
                    delta[comparator, candidate] = _later_delta(
                        F, comparator, candidate, known, k, a, scale_trace)
        colmin = np.min(delta, axis=0)
        chosen, best = _select(colmin, remaining, eps, tie_band)
        trace.append(dict(generation=len(groups), known_before=known.copy(),
                          delta=delta.copy(), col_min=colmin.copy(), best=best,
                          tolerance=abs(eps*best), tie_band=tie_band,
                          chosen=chosen.copy()))
        groups.append(chosen.copy())
        known = chosen + known
    remaining = [j for j in range(d) if j not in known]
    # Preserve the possibly empty final generation emitted by the exact R source.
    groups.append(remaining)
    order = remaining + known
    return dict(groups=groups, order=order, order_trace=trace,
                scaling_trace=scale_trace or [])


def _validate_groups(groups, d, order=None):
    groups = [[int(v) for v in group] for group in groups]
    if any(not group for group in groups[:-1]):
        raise ValueError("Only the R-emitted terminal empty generation is supported; interior empty blocks are invalid")
    flat = [v for group in groups for v in group]
    if sorted(flat) != list(range(d)):
        raise ValueError("groups must partition all nodes exactly once")
    expected_order = [v for group in groups[::-1] for v in group]
    order = expected_order if order is None else list(map(int, order))
    if sorted(order) != list(range(d)):
        raise ValueError("order must be a permutation")
    # R uses block sizes, so provided order must place matching blocks together.
    start = 0
    for group in groups[::-1]:
        if set(order[start:start+len(group)]) != set(group):
            raise ValueError("order is not compatible with generation blocks")
        start += len(group)
    return groups, order


def _postprocess(B):
    clipped = np.maximum(B, 0.0)
    A0 = np.sqrt(clipped)
    norms = np.sqrt(_sum(A0 ** 2, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        A = A0 / norms[:, None]
    return dict(A2_signed=B, A2_clipped=clipped, A_before_normalization=A0,
                row_norms=norms, A=A)


def coefficient_reference(F, k, groups, order=None, *, collect_scales=False,
                          radius_ties="include", global_radius=False,
                          clip_during=False, normalize=True,
                          mask_same_generation=True):
    """Port of R A_generations; clipping occurs after the recursion by default.

    Reference R does not itself postprocess. We also return the paper/old driver's
    clipped, square-rooted and row-normalized matrices as separately named stages.
    clip_during/global_radius/topk are explicit diagnostic departures.
    """
    F = np.asarray(F, float)
    d = F.shape[1]
    if d < 2:
        raise ValueError("Pinned R coefficient routine requires at least two nodes")
    groups, order = _validate_groups(groups, d, order)
    Z = F[:, order]
    trace = [] if collect_scales else None
    cache = {}
    def sigma(nodes):
        nodes = tuple(nodes)
        if not nodes:
            return 0.0
        if nodes not in cache:
            cache[nodes] = sigma_coefficient(Z, nodes, k, trace=trace,
                radius_ties=radius_ties, global_radius=global_radius)
        return cache[nodes]
    b = np.zeros((d, d))
    for i in range(d-1, 0, -1):
        b[i, i] = sigma(range(i, d)) - sigma(range(i+1, d))
        if clip_during:
            b[i, i] = max(b[i, i], 0.0)
    b[0, 0] = sigma(range(d)) - float(_sum(np.diag(b)))
    if clip_during:
        b[0, 0] = max(b[0, 0], 0.0)
    block_of = {}
    for g, group in enumerate(groups):
        for node in group:
            block_of[node] = g
    raw_steps = []
    for i in range(d-1):
        for j in range(i+1, d):
            value = (sigma([i] + list(range(j+1, d)))
                     - float(_sum(b[i, i:j])) - sigma(range(j+1, d)))
            b[i, j] = max(value, 0.0) if clip_during else value
            same_generation = block_of[order[i]] == block_of[order[j]]
            if same_generation and mask_same_generation:
                b[i, j] = 0.0
            raw_steps.append(dict(i=i, j=j, child=order[i], source=order[j],
                                  raw_value=float(value),
                                  masked_same_generation=bool(same_generation and mask_same_generation),
                                  stored_value=float(b[i, j])))
    original = np.zeros_like(b)
    original[np.ix_(order, order)] = b
    ans = _postprocess(original)
    if not normalize:
        ans["A"] = ans["A_before_normalization"].copy()
    ans.update(A2_ordered_signed=b, order=order, groups=groups,
               coefficient_trace=raw_steps, scaling_trace=trace or [])
    return ans


def groupcut_coefficients(F, k, groups, *, clip_during=False,
                          radius_ties="include", global_radius=False,
                          collect_scales=False, normalize=True):
    """Population-valid set-cut estimator; NOT identical to R's finite recursion."""
    F = np.asarray(F, float)
    d = F.shape[1]
    groups, order = _validate_groups(groups, d)
    trace = [] if collect_scales else None
    cache = {}
    def sigma(nodes):
        key = tuple(sorted(nodes))
        if not key:
            return 0.0
        if key not in cache:
            cache[key] = sigma_coefficient(F, key, k, trace=trace,
                radius_ties=radius_ties, global_radius=global_radius,
                sort_squares=True)
        return cache[key]
    B = np.zeros((d, d))
    for t, G in enumerate(groups):
        E = [v for g in groups[:t] for v in g]
        for i in G:
            v = sigma([i] + E) - sigma(E)
            B[i, i] = max(v, 0.0) if clip_during else v
            mass = B[i, i]
            for u in range(t-1, -1, -1):
                earlier = [v for g in groups[:u] for v in g]
                values = []
                for j in groups[u]:
                    S = earlier + [v for v in groups[u] if v != j]
                    v = sigma([i] + S) - sigma(S) - mass
                    B[i, j] = max(v, 0.0) if clip_during else v
                    values.append(B[i, j])
                mass += float(_sum(sorted(values)))
    result = _postprocess(B)
    if not normalize:
        result["A"] = result["A_before_normalization"].copy()
    result.update(groups=groups, order=order, A2_ordered_signed=B[np.ix_(order,order)],
                  scaling_trace=trace or [])
    return result


def margins_reference(A, delta=0.1):
    """Port of mwp_gr_eps with no diagonal safeguard added to reference behavior."""
    A = np.asarray(A, float)
    d = len(A)
    H = np.zeros_like(A)
    for source in range(d):
        for child in range(d):
            if source == child:
                continue
            mid = [0.0]
            for k in range(d):
                if k in (source, child):
                    continue
                prod = A[child, k] * A[k, source]
                if prod > 0:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        mid.append(float(np.divide(prod, A[k, k])))
                elif not np.isfinite(prod):
                    mid.append(np.nan)
            H[child, source] = np.nanmax(mid)
    gap = A - H
    np.fill_diagonal(gap, 0)
    # R does not inspect the diagonal in its final off-diagonal `if`. NaN
    # diagonal denominators enter midpath, then max(..., na.rm=TRUE) removes
    # those terms. A NaN OFF-diagonal target instead makes R's `if` error.
    # Preserve the former behavior and explicitly reject the latter state.
    off_diagonal = ~np.eye(d,dtype=bool)
    if np.isnan(A[off_diagonal]).any():
        raise FloatingPointError("R mwp_gr_eps cannot compare a NaN off-diagonal coefficient")
    edges = {(j, i) for i in range(d) for j in range(d)
             if i != j and (H[i,j] + delta < A[i,j])}
    status = "ok" if np.isfinite(A).all() else "nonfinite_reference_coefficients"
    return dict(H=H, margins=gap,
                positive_margins=np.where(A > 0, gap, 0.0),
                edges=edges, status=status)


def reference_pipeline(X, a=1.3, eps=0.1, k1=250, k2=100, delta=0.1, *,
                       groups=None, order=None, frechet=None, collect_scales=False,
                       coefficient_options=None, order_options=None,
                       apply_threshold=True):
    """Complete named R-compatible reference, with optional fixed order/groups."""
    started = time.perf_counter()
    F = frechet_reference(X) if frechet is None else np.asarray(frechet, float)
    if groups is None:
        ordering = order_reference(F, k1, a, eps, collect_scales=collect_scales,
                                   **(order_options or {}))
        groups, order = ordering["groups"], ordering["order"]
    else:
        groups, order = _validate_groups(groups, F.shape[1], order)
        ordering = dict(groups=groups, order=order, order_trace=[], scaling_trace=[])
    coeff = coefficient_reference(F, k2, groups, order,
                                  collect_scales=collect_scales,
                                  **(coefficient_options or {}))
    out = dict(estimator="R-compatible-sequential", F=F, **ordering)
    out.update(coeff)
    out["scaling_trace"] = ordering["scaling_trace"] + coeff["scaling_trace"]
    if apply_threshold:
        out.update(margins_reference(out["A"], delta))
    out["runtime_seconds"] = time.perf_counter() - started
    return out


def research_pipeline(X, a=1.3, eps=0.1, k1=250, k2=100, delta=0.1, *,
                      square_floor=1e-12, diagonal_floor=1e-6,
                      group_tie_band=5e-12, edge_boundary_band=1e-10,
                      collect_scales=False, frechet=None, groups=None,
                      coefficient_mode="sequential"):
    """Canonical-observation R wrapper with explicit ambiguous-pair abstention.

    Canonical keys are the complete observed rank columns in their input row
    sequence. This removes node-name dependence, but is NOT sample-row-order
    invariant. Duplicate rank columns are exchangeable; coefficients are orbit
    averaged for reporting and all incident pair decisions abstain. No total
    causal ordering is inferred within a generation. Floors are frozen controls,
    not tuned on synthetic truth; dropping an undefined path is never permitted.
    """
    started = time.perf_counter()
    F = frechet_reference(X) if frechet is None else np.asarray(frechet, float)
    d = F.shape[1]
    keys = [tuple(F[:, j]) for j in range(d)]
    canonical = sorted(range(d), key=lambda j: keys[j])
    inverse = np.argsort(canonical)
    canonical_groups = None if groups is None else [sorted(inverse[g].tolist()) for g in groups]
    canon = reference_pipeline(X, a, eps, k1, k2, delta,
                               frechet=F[:, canonical], collect_scales=collect_scales,
                               groups=canonical_groups,
                               order_options=dict(tie_band=group_tie_band),
                               apply_threshold=False)
    if coefficient_mode == "groupcut":
        grouped = groupcut_coefficients(F[:,canonical],k2,canon["groups"],
                                        clip_during=False,collect_scales=collect_scales)
        canon.update(grouped)
    elif coefficient_mode != "sequential":
        raise ValueError(coefficient_mode)
    equivalence = []
    for j in range(d):
        if not any(j in block for block in equivalence):
            equivalence.append([k for k in range(d) if keys[canonical[k]] == keys[canonical[j]]])
    duplicates = [block for block in equivalence if len(block) > 1]
    B = canon["A2_signed"].copy()
    # Reynolds average over permutations of equal observed columns; diagonal
    # and off-diagonal orbits are distinct under simultaneous relabeling.
    original = B.copy()
    for left in equivalence:
        for right in equivalence:
            block = original[np.ix_(left, right)]
            if left != right:
                B[np.ix_(left, right)] = float(_sum(block) / block.size)
            elif len(left) > 1:
                diagonal_mean = float(_sum(np.diag(block)) / len(left))
                off = ~np.eye(len(left), dtype=bool)
                off_mean = float(_sum(block[off]) / np.sum(off))
                B[np.ix_(left, left)] = off_mean
                B[left, left] = diagonal_mean
    square_tolerance = square_floor * np.maximum(1.0,np.max(np.abs(B),axis=1))
    B[np.abs(B) <= square_tolerance[:,None]] = 0.0
    processed = _postprocess(B)
    A = processed["A"]
    invalid_normalization = set(np.flatnonzero(~np.isfinite(A).all(axis=1)))
    # A zero-row representation is only an export convention for an unresolved
    # node. Every incident decision/score explicitly abstains below.
    A = np.nan_to_num(A,nan=0.0,posinf=0.0,neginf=0.0)
    processed["A"] = A
    bad_nodes = invalid_normalization | set(np.flatnonzero(np.diag(A) <= diagonal_floor))
    ambiguous_nodes = {j for block in duplicates for j in block} | bad_nodes
    uncertain = np.zeros((d, d), bool)
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            if i in ambiguous_nodes or j in ambiguous_nodes:
                uncertain[i,j] = True
            for k in range(d):
                if k in (i,j):
                    continue
                if k in invalid_normalization and A[i,k] > 0:
                    # The zero row exported for k is not certified support.
                    uncertain[i,j] = True
                if (k in ambiguous_nodes or not np.isfinite(A[k,k])
                        or A[k,k] <= diagonal_floor):
                    product = A[i,k] * A[k,j]
                    if not np.isfinite(product) or product > 0:
                        uncertain[i,j] = True
    edge_info = margins_reference(A, delta)
    edge_scale = np.maximum(1.0,np.maximum(np.abs(A),np.abs(edge_info["H"])))
    boundary = (np.isfinite(edge_info["margins"])
                & (np.abs(edge_info["margins"]-delta) <= edge_boundary_band*edge_scale))
    np.fill_diagonal(boundary,False)
    uncertain |= boundary
    edge_info["edges"] = {(j,i) for j,i in edge_info["edges"] if not uncertain[i,j]}
    edge_info["margins"][uncertain] = np.nan
    edge_info["positive_margins"][uncertain] = np.nan
    scores = A.copy()
    scores[uncertain] = np.nan
    # Merge generation intervals touched by duplicate equivalence classes. This
    # reports only stable partial-order information for indistinguishable nodes.
    groups = [g.copy() for g in canon["groups"] if g]
    original_group_labels = {j:t for t,g in enumerate(groups) for j in g}
    while True:
        labels = {j:t for t,g in enumerate(groups) for j in g}
        changed = False
        for block in duplicates:
            lo,hi = min(labels[j] for j in block),max(labels[j] for j in block)
            if lo != hi:
                groups[lo:hi+1] = [[j for g in groups[lo:hi+1] for j in g]]
                changed = True
                break
        if not changed:
            break
    # Merging exchangeable classes can also merge previously distinct blocks.
    # Their intervening orientations are unresolved, not fresh causal negatives.
    for group in groups:
        for i in group:
            for j in group:
                if i != j and original_group_labels[i] != original_group_labels[j]:
                    uncertain[i,j] = True
    edge_info["edges"] = {(j,i) for j,i in edge_info["edges"] if not uncertain[i,j]}
    edge_info["margins"][uncertain] = np.nan
    edge_info["positive_margins"][uncertain] = np.nan
    scores[uncertain] = np.nan
    out = dict(canon)
    out.update(processed)
    out.update(edge_info)
    for name in ("A2_signed","A2_clipped","A_before_normalization","A","H","margins","positive_margins"):
        M = out[name]
        original_labels = np.empty_like(M)
        original_labels[np.ix_(canonical,canonical)] = M
        out[name] = original_labels
    out["F"] = F
    out["row_norms"] = processed["row_norms"][inverse]
    out["scores"] = np.empty_like(scores)
    out["scores"][np.ix_(canonical,canonical)] = scores
    out["abstention_mask"] = np.empty_like(uncertain)
    out["abstention_mask"][np.ix_(canonical,canonical)] = uncertain
    out["edges"] = {(canonical[j],canonical[i]) for j,i in edge_info["edges"]}
    out["groups"] = [[canonical[j] for j in g] for g in groups]
    out["groups_semantics"] = "source-first partial-order blocks; intervals joined by exchangeable duplicate classes are unresolved and no within-block edge is asserted"
    out["order"] = [j for g in out["groups"][::-1] for j in g]
    out["duplicate_classes"] = [[canonical[j] for j in g] for g in duplicates]
    out["small_diagonal_nodes"] = sorted(canonical[j] for j in bad_nodes)
    out["invalid_normalization_nodes"] = sorted(canonical[j] for j in invalid_normalization)
    out["edge_boundary_mask"] = np.empty_like(boundary)
    out["edge_boundary_mask"][np.ix_(canonical,canonical)] = boundary
    out["square_tolerances"] = square_tolerance[inverse]
    out["canonical_order"] = canonical
    out["trace_coordinate_system"] = "canonical"
    out["raw_coefficient_A2_ordered_signed"] = out["A2_ordered_signed"].copy()
    out["A2_ordered_signed"] = out["A2_signed"][np.ix_(out["order"],out["order"])]
    out["estimator"] = "Canonical-observation-R-safe" if coefficient_mode=="sequential" else "Canonical-groupcut-signed-safe"
    out["status"] = "partial_abstention" if uncertain.any() else edge_info["status"]
    out["runtime_seconds"] = time.perf_counter() - started
    return out
