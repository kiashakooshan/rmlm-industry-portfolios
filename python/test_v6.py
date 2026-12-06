"""Regression tests for V6 (run: python test_v6.py)."""
import numpy as np
from rmlm.fast_lib import *
from v6_common import *
from v6_features import make_graph, features
def test_truth_relabel_invariance():
    from v6_features import gen_C
    for s in range(5):
        rng = np.random.default_rng(s); A = A_from_C(gen_C(30, "er", 0.1, rng)); p = rng.permutation(30); t0 = hard_threshold_dag(A, TRUTH_DELTA); t1 = hard_threshold_dag(A[np.ix_(p, p)], TRUTH_DELTA); pinv = np.argsort(p)       # new index a holds old node p[a]
        assert {(int(p[j]), int(p[i])) for (j, i) in t1} == t0
def test_truth_is_acyclic():
    rng = np.random.default_rng(3); from v6_features import gen_C
    A = A_from_C(gen_C(30, "er", 0.15, rng)); T = hard_threshold_dag(A, TRUTH_DELTA)
    assert is_acyclic(T, 30)                          # path-based minimality is tested in v6_audit_close.py (100/100 graphs)
def test_projection_acyclic_and_deterministic():
    rng = np.random.default_rng(0); M = rng.random((30, 30)); np.fill_diagonal(M, 0)
    e1, e2 = greedy_dag(M, 0.2), greedy_dag(M, 0.2); assert e1 == e2 and is_acyclic(e1, 30) and not is_acyclic(edge_set(M, 0.2), 30)
def test_projection_keeps_acyclic_input():
    M = np.zeros((5, 5)); M[0, 1] = .9; M[1, 2] = .8; M[2, 3] = .7; assert greedy_dag(M, .5) == {(0, 1), (1, 2), (2, 3)}
    M[3, 0] = .6; assert (3, 0) not in greedy_dag(M, .5)
def test_features_label_free_and_finite():
    X, T, an, meta = make_graph(8000); F, off = features(X, 4, 1); assert np.isfinite(F).all() and F.shape == (870, 21)
if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
