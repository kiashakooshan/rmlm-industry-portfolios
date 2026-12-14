"""V6.1 regression tests (python test_v61.py)."""
import numpy as np
from v61_learn import greedy_dag2, prune_ml, to_mat, edge_set, is_acyclic
from v61_gen import gen_sem, gen_ml
def test_prune_removes_exact_two_step_edge():
    A = np.eye(3); A[1, 0] = .8; A[2, 1] = .7; A[2, 0] = A[2, 1] * A[1, 0]  # 0->1->2 and the redundant 0->2 (A20 = A21*A10/A11)
    E = {(0, 1), (1, 2), (0, 2)}; assert prune_ml(E, A, 0.0) == {(0, 1), (1, 2)}
    A[2, 0] = .9; assert prune_ml(E, A, 0.0) == E                       # a genuinely stronger direct effect is kept
def test_prune_needs_both_support_edges():
    A = np.eye(3); A[1, 0] = .8; A[2, 1] = .7; A[2, 0] = A[2, 1] * A[1, 0]; assert prune_ml({(0, 1), (0, 2)}, A, 0.0) == {(0, 1), (0, 2)}
def test_projection_acyclic_and_labelfree_ties():
    rng = np.random.default_rng(1); M = np.round(rng.random((20, 20)), 1); np.fill_diagonal(M, 0); sec = rng.random((20, 20)); E = greedy_dag2(M, .3, sec); assert is_acyclic(E, 20)
    p = rng.permutation(20); Ep = greedy_dag2(M[np.ix_(p, p)], .3, sec[np.ix_(p, p)]); back = {(int(p[a]), int(p[b])) for (a, b) in Ep}; assert len(E ^ back) <= 2   # ties broken label-free by sec; only exact (score, sec) ties can differ
def test_sem_extremal_contains_direct_edges():
    for g in range(8000, 8004):
        s = dict(kind="sem", gid=g, d=20, n=200, family="linear_er", density=.12, c=0., noise="frechet", alpha=2.); X, direct, anc, ext, ok = gen_sem(s); assert ok and direct <= ext and ext <= anc
def test_ml_truth_labels_equal_extremal():
    s = dict(kind="ml", gid=1, d=20, n=200, structure="er", density=.1, c=0.); X, T, an, ext, ok = gen_ml(s); assert T == ext
if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
