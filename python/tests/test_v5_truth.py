"""Regression test for the V5 audit finding: ground truth must use delta=1e-9, not 0 (delta=0 keeps float-noise redundant edges)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from rmlm.fast_lib import simulate_rmlm, hard_threshold_dag, reach_edges

def test_truth_is_subset_of_generating_edges():
    for s in range(5000, 5010):
        X, A, C = simulate_rmlm(30, 50, 0.1, seed=s); t = hard_threshold_dag(A, 1e-9)
        assert all(C[i, j] > 0 for (j, i) in t)
        assert t <= reach_edges(A)

def test_delta_zero_keeps_redundant_edges():
    extra = [len(hard_threshold_dag(simulate_rmlm(30, 50, 0.1, seed=s)[1], 0.0)) - len(hard_threshold_dag(simulate_rmlm(30, 50, 0.1, seed=s)[1], 1e-9)) for s in range(5000, 5005)]
    assert min(extra) > 0     # documents the bug that V5 found
