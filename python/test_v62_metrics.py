"""Tests for the shared tie-aware metric library (python test_v62_metrics.py)."""
import numpy as np
from sklearn.metrics import average_precision_score as SK
from v62_metrics import *
def test_matches_sklearn_with_and_without_ties():
    rng = np.random.default_rng(0)
    for t in range(50):
        n = int(rng.integers(20, 300)); y = rng.random(n) < rng.uniform(.05, .5); s = rng.random(n) if t % 2 else np.round(rng.random(n), 1)
        if y.any(): assert abs(average_precision(s, y) - SK(y, s)) < 1e-12
def test_all_equal_scores_gives_prevalence():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 1], bool); assert abs(average_precision(np.zeros(10), y) - y.mean()) < 1e-12
def test_tied_permutation_invariance():
    rng = np.random.default_rng(1); s = np.round(rng.random(200), 1); y = rng.random(200) < .2; a = average_precision(s, y)
    for _ in range(10): p = rng.permutation(200); assert abs(average_precision(s[p], y[p]) - a) < 1e-12
def test_no_positives_is_nan():
    assert np.isnan(average_precision(np.arange(5.), np.zeros(5, bool))); assert np.isnan(directed_ap(np.random.rand(4, 4), np.zeros((4, 4), bool)))
def test_perfect_and_reversed():
    y = np.array([1, 1, 0, 0, 0], bool); s = np.array([5., 4, 3, 2, 1]); assert average_precision(s, y) == 1.0; r = average_precision(-s, y); assert r < 0.5 and abs(r - SK(y, -s)) < 1e-12
def test_mask_excludes_entries():
    s = np.array([.9, .8, .7, .1]); y = np.array([1, 0, 1, 0], bool); m = np.array([1, 0, 1, 1], bool); assert abs(average_precision(s, y, m) - 1.0) < 1e-12
    M = np.random.default_rng(2).random((4, 4)); Y = np.zeros((4, 4), bool); Y[0, 1] = True; Y[2, 3] = True; M2 = M.copy(); np.fill_diagonal(M2, 99.0); assert directed_ap(M, Y) == directed_ap(M2, Y)      # diagonal never enters
def test_skeleton_or_max_aggregation():
    d = 4; Y = np.zeros((d, d), bool); Y[0, 1] = True; Y[2, 3] = True; M = np.zeros((d, d)); M[1, 0] = .9; M[3, 2] = .8            # edges scored only in the REVERSE direction still count for the skeleton
    assert skeleton_ap(M, Y) == 1.0 and directed_ap(M, Y) < 1.0
    M2 = np.zeros((d, d)); M2[0, 1] = .9; M2[1, 0] = .1; assert skeleton_ap(M2, Y, "max") >= skeleton_ap(M2, Y, "mean") - 1e-12
def test_ancestor_scores_use_path_closure():
    d = 4; M = np.zeros((d, d)); M[0, 1] = .9; M[1, 2] = .8; M[2, 3] = .7; Yanc = np.zeros((d, d), bool)
    for j in range(d):
        for i in range(j + 1, d): Yanc[j, i] = True                         # chain 0->1->2->3: all ordered pairs j<i are ancestors
    C = path_closure_scores(M); assert abs(C[0, 3] - .9 * .8 * .7) < 1e-12 and abs(C[0, 2] - .72) < 1e-12
    assert ancestor_ap(M, Yanc, True) == 1.0 and ancestor_ap(M, Yanc, False) < 1.0   # raw edge scores are zero for the non-adjacent ancestors
if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
