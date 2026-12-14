"""Regression tests for the V6.4 pair-increment candidate (oracle recovery, invalid groups, zero/small diagonal and row, ties/groups, row/node permutations, metric consistency)."""
import glob, json, os, numpy as np, pytest
import v64_pair_increment as P
FIX = os.environ.get("V64_FIXTURES", "/tmp/claude-0/reffix")
def oracles():
    return sorted(glob.glob(f"{FIX}/inputs/hand_*_oracle.npz"))
pytestmark = pytest.mark.skipif(not os.path.isdir(f"{FIX}/inputs"), reason="extract R_REFERENCE_FIXTURES.zip and set V64_FIXTURES")

def test_oracle_recovery_all_ten_valid_cases():
    n = 0
    for f in oracles():
        z = np.load(f); A = z["A"]; groups = json.loads(str(z["groups_json"])); d = len(A)
        dd = np.all(A - np.diag(np.diag(A)) <= np.diag(A)[None, :] + 1e-12)       # column diagonal dominance assumption
        Q = (A ** 2).T; B = P.pair_increment(Q, np.ones(d), groups); err = np.abs(B - A ** 2).max()
        assert dd, f"{f}: fixture violates the stated assumption"
        assert err < 1e-12, (f, err); n += 1
    assert n == 10

def test_invalid_generation_is_a_counterexample():
    z = np.load(f"{FIX}/inputs/hand_chain3_oracle.npz"); A = z["A"]; Q = (A ** 2).T
    B = P.pair_increment(Q, np.ones(3), [[0, 1, 2]])                                # chain forced into one generation: same-generation entries are not estimated
    assert np.abs(B - A ** 2).max() > 0.1

def test_zero_mass_row_is_unresolved_not_absent_edge():
    rng = np.random.default_rng(0); n, d = 400, 4; F = rng.pareto(2.0, (n, d)) + 1e-3
    Q, w, idx, thr = P.angular_sample(F, 60); B = P.pair_increment(Q, w, [[0, 1], [2], [3]]); B[3, :] = 0.0     # force a zero-mass row
    A, unres = P.normalise_rows(B); assert unres[3] and np.isnan(A[3]).all()
    H, E = P.margins(A, 0.1); unc = P.guard_mask(A, unres, H, 0.1); assert unc[3, :3].all() and unc[:3, 3].all()    # all incident ordered pairs abstain

def test_small_diagonal_path_abstains():
    A = np.array([[1, 0, 0], [0.7, 1e-9, 0.0], [0.7, 0.7, 0.9]], float); A[0, :] = [1, 0.0, 0.0]
    A = A / np.linalg.norm(A, axis=1, keepdims=True); H, E = P.margins(A, 0.1); unc = P.guard_mask(A, np.zeros(3, bool), H, 0.1)
    assert unc[1, :].any() and unc[:, 1].any()                                        # pairs through the tiny-diagonal node are flagged, never treated as certified absent

def _random_case(seed=1, n=500, d=6):
    rng = np.random.default_rng(seed); F = (rng.pareto(2.0, (n, d)) + 1.0).round(3)   # rounding creates ties
    return F, [[0, 3], [1], [2, 4], [5]]

def test_within_group_order_and_peer_relabel_do_not_matter():
    F, g = _random_case(); Q, w, *_ = P.angular_sample(F, 80)
    B1 = P.pair_increment(Q, w, g); B2 = P.pair_increment(Q, w, [list(reversed(x)) for x in g]); assert np.array_equal(B1, B2)

def test_coupled_node_permutation_equivariance():
    F, g = _random_case(2); d = F.shape[1]; p = np.random.default_rng(3).permutation(d)          # new index a = old node p[a]
    B0 = P.pair_increment(*P.angular_sample(F, 80)[:2], g); Fp = F[:, p]; inv = np.argsort(p); gp = [[int(inv[v]) for v in G] for G in g]
    Bp = P.pair_increment(*P.angular_sample(Fp, 80)[:2], gp); assert np.abs(Bp[np.ix_(inv, inv)] - B0).max() < 1e-12

def test_row_permutation_invariance():
    F, g = _random_case(4); r = np.random.default_rng(5).permutation(len(F))
    B0 = P.pair_increment(*P.angular_sample(F, 80)[:2], g); B1 = P.pair_increment(*P.angular_sample(F[r], 80)[:2], g); assert np.abs(B0 - B1).max() < 1e-12

def test_nonnegative_weights_sum_and_shared_sample():
    F, g = _random_case(6); Q, w, idx, thr = P.angular_sample(F, 80); assert abs(w.sum() - F.shape[1]) < 1e-12 and (w > 0).all() and len(idx) >= 80
    Q2, w2, idx2, _ = P.angular_sample(F, 80); assert np.array_equal(Q, Q2) and np.array_equal(idx, idx2)           # sample does not depend on the node subset / groups
    for gg in (g, [[0, 1, 2, 3, 4, 5]], [[5], [4], [3], [2], [1], [0]]): assert (P.pair_increment(Q, w, gg) >= 0).all()

def test_metric_consistency_ties_and_abstention_last():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(7); d = 6; S = rng.integers(0, 4, (d, d)).astype(float); Y = rng.random((d, d)) < 0.3; np.fill_diagonal(Y, False)
    m = ~np.eye(d, dtype=bool); assert abs(P.margin_ap_abstain_last(S, Y, np.zeros((d, d), bool)) - average_precision_score(Y[m], S[m])) < 1e-12
    ab = np.zeros((d, d), bool); i, j = np.argwhere(Y & m)[0]; S2 = S.copy(); S2[i, j] = 100.0; ab[i, j] = True       # abstained top-scored positive must rank last
    a_ab = P.margin_ap_abstain_last(S2, Y, ab); a_no = P.margin_ap_abstain_last(S2, Y, np.zeros((d, d), bool)); assert a_ab < a_no
    assert P.margin_ap_abstain_last(S, Y, ab) == P.margin_ap_abstain_last(S + 5, Y, ab)                             # invariant to monotone shift
