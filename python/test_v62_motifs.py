"""Regression tests for the unavailable-uncertainty branch of the V6.2 uncertainty rule (follow-up maintenance)."""
import numpy as np
import v62_motifs as M

def _A():  # chain 2->1->0 plus direct 2->0 that is redundant (exact max-linear), finite log-gap = 0 -> removable only if band is available
    C = np.zeros((3, 3)); C[0, 0] = C[1, 1] = C[2, 2] = 1.0; C[1, 2] = 0.8; C[0, 1] = 0.8; C[0, 2] = 0.3
    A = M.Aun(C); return A / np.linalg.norm(A, axis=1, keepdims=True)

def test_unavailable_band_abstains_and_retains():
    A = _A(); E0 = {(2, 1), (1, 0), (2, 0)}; g, m = M.gap_edge(A, (2, 0), E0); assert np.isfinite(g) and m == 1
    # inflate the gap slightly so that gap>0 but small: r>0 would remove it if sd were huge (legacy bug)
    A2 = A.copy(); A2[0, 2] *= 1.05
    E, dec = M.unc_rule(A2, E0, lambda e, E: float("nan"), z=2, r=1.0)
    assert dec[(2, 0)] == "abstain" and (2, 0) in E and all(v != "remove" for v in dec.values())

def test_legacy_sd_would_remove(monkeypatch):
    A2 = _A(); A2[0, 2] *= 1.05; E0 = {(2, 1), (1, 0), (2, 0)}
    E, dec = M.unc_rule(A2, E0, lambda e, E: 1e9, z=2, r=1.0); assert dec[(2, 0)] == "remove"   # documents the old behaviour

def test_bootstrap_sd_fn_fewer_than_three_draws_is_nan(monkeypatch):
    A = _A(); E0 = {(2, 1), (1, 0), (2, 0)}; monkeypatch.setattr(M, "LEGACY_SD", False)
    f = M.bootstrap_sd_fn([A, A])               # only 2 usable draws
    assert np.isnan(f((2, 0), E0))
    f3 = M.bootstrap_sd_fn([A, A * 1.01, A * 0.99, A]); assert np.isfinite(f3((2, 0), E0))
    monkeypatch.setattr(M, "LEGACY_SD", True); assert M.bootstrap_sd_fn([A, A])((2, 0), E0) == 1e9
