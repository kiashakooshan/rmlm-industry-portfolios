"""V6.3 guard for the archived V6.2 motif policy; no model fitting.

This module preserves V6.2's two-hop coefficient policy and thresholds. It fixes
one failure state: an unavailable uncertainty band cannot authorize deletion.
It does NOT turn that policy into a calibrated equivalence test or replace its
closure entries with fitted structural edge weights. The separate explicit-
weight path diagnostic makes that distinction testable.

Call with ``gap_fn=v62_motifs.gap_edge`` after importing the archived module in
its original environment. The bootstrap guard and rule must be used together.
No graph IDs, simulators, historical outputs, or model weights are accessed.
"""
from __future__ import annotations

from collections import deque
from math import exp, isfinite, log
from typing import Callable, Iterable, Mapping

import numpy as np

Edge = tuple[int, int]  # (parent, child)
LEGACY_MISSING_SD = 1e9


def bootstrap_sd_fn_guarded(
    coefficient_draws: Iterable[np.ndarray],
    *,
    gap_fn: Callable,
    min_finite: int = 3,
) -> Callable:
    """Return empirical SD; NaN means unavailable, never weak evidence.

    Retains the historical ddof=1 and finite-gap filtering. No minimum sample
    count here supplies a statistical coverage guarantee. The default 3 merely
    makes the archived availability condition explicit.
    """
    if min_finite < 3:
        raise ValueError("At least three finite draws are required by this guard")
    draws = tuple(coefficient_draws)

    def sd_fn(edge: Edge, retained: set[Edge]) -> float:
        gaps = [gap_fn(A, edge, retained)[0] for A in draws]
        finite = [g for g in gaps if np.isfinite(g)]
        if len(finite) < min_finite:
            return float("nan")
        sd = float(np.std(finite, ddof=1))
        return sd if np.isfinite(sd) and sd >= 0 else float("nan")

    return sd_fn


def unc_rule_guarded(
    Ahat: np.ndarray,
    E0: Iterable[Edge],
    sd_fn: Callable,
    z: float,
    r: float,
    *,
    gap_fn: Callable,
    tie: float = 1e-9,
) -> tuple[set[Edge], dict[Edge, str]]:
    """V6.2's policy with explicit missing/invalid uncertainty abstention.

    For valid uncertainty this intentionally preserves the archived decisions,
    candidate sorting and protected supports. A numeric 1e9 is also treated as
    unavailable, to catch accidental use of the archived sentinel. A real SD
    exactly equal to 1e9 is conservatively rejected. No-competitor/protected
    ``retain`` is an operational choice, not a certificate of a direct cause.
    """
    if not all(isfinite(x) for x in (z, r, tie)) or not (0 <= r < z and tie >= 0):
        raise ValueError("Require finite 0 <= r < z and tie >= 0")
    original = set(E0)
    retained = set(original)
    protected: set[Edge] = set()
    decisions: dict[Edge, str] = {}
    for edge in sorted(original, key=lambda e: gap_fn(Ahat, e, original)[0]):
        gap, middle = gap_fn(Ahat, edge, retained)
        if middle is None or edge in protected:
            decisions[edge] = "retain"
            continue
        sd = float(sd_fn(edge, retained))
        if (not isfinite(gap) or not isfinite(sd) or sd < 0
                or sd == LEGACY_MISSING_SD):
            decisions[edge] = "abstain"
            continue
        if gap > z * sd + tie:
            decisions[edge] = "retain"
        elif gap <= r * sd + tie:
            decisions[edge] = "remove"
            retained.discard(edge)
            protected.update(((edge[0], middle), (middle, edge[1])))
        else:
            decisions[edge] = "abstain"
    return retained, decisions


def explicit_weight_path_diagnostic(
    observed_coefficient: float,
    source_innovation_scale: float,
    edge: Edge,
    retained: Iterable[Edge],
    edge_weights: Mapping[Edge, float],
) -> tuple[float, float | None]:
    """Log gap versus ALL retained paths, using EXPLICIT structural weights.

    Returns (log_gap, best_alternative_coefficient), with (inf, None) when no
    alternative route exists. Excludes the tested edge, requires a DAG, and
    uses only actual retained arcs. Missing/invalid weights raise an error.
    This diagnostic is not called by unc_rule_guarded and is not fitted here.
    Do not populate ``edge_weights`` automatically from closure coefficients:
    their ratios can contain influence carried by omitted routes.
    """
    if not isfinite(observed_coefficient) or observed_coefficient <= 0:
        raise ValueError("Observed coefficient must be finite and positive")
    if not isfinite(source_innovation_scale) or source_innovation_scale <= 0:
        raise ValueError("Source innovation scale must be finite and positive")
    original = set(retained)
    if edge not in original:
        raise ValueError("The tested edge must be retained")
    nodes = set(edge)
    children: dict[int, list[tuple[int, float]]] = {}
    indegree: dict[int, int] = {}
    for parent, child in original:
        if parent == child:
            raise ValueError("A DAG has no self loops")
        weight = edge_weights.get((parent, child))
        if weight is None or not isfinite(weight) or weight <= 0:
            raise ValueError("Every retained arc needs an explicit positive finite weight")
        nodes.update((parent, child))
        children.setdefault(parent, []).append((child, float(weight)))
        indegree[child] = indegree.get(child, 0) + 1
    queue = deque(sorted(node for node in nodes if indegree.get(node, 0) == 0))
    order = []
    while queue:
        parent = queue.popleft()
        order.append(parent)
        for child, _ in children.get(parent, ()):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(order) != len(nodes):
        raise ValueError("Retained graph must be acyclic")
    source, target = edge
    best_log = {node: -float("inf") for node in nodes}
    best_log[source] = 0.0
    for parent in order:
        if not isfinite(best_log[parent]):
            continue
        for child, weight in children.get(parent, ()):
            if (parent, child) == edge:
                continue
            best_log[child] = max(best_log[child], best_log[parent] + log(weight))
    if not isfinite(best_log[target]):
        return float("inf"), None
    log_alternative = log(source_innovation_scale) + best_log[target]
    alternative = exp(log_alternative)
    if not isfinite(alternative) or alternative <= 0:
        raise ValueError("Path coefficient exceeds the finite positive numeric range")
    return log(observed_coefficient) - log_alternative, alternative
