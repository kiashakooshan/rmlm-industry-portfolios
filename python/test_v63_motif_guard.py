"""Small deterministic regressions; no simulation IDs or cohort outputs.

python test_v63_motif_guard.py --legacy /path/to/python/v62_motifs.py
"""
import argparse
import ast
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np

from v63_motif_guard import (
    bootstrap_sd_fn_guarded,
    explicit_weight_path_diagnostic,
    unc_rule_guarded,
)


def load_archived_functions(path):
    """Execute only three audited pure definitions, avoiding top-level imports."""
    source = Path(path).read_text()
    names = {"gap_edge", "unc_rule", "bootstrap_sd_fn"}
    defs = [node for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in defs} != names:
        raise ValueError("Expected archived motif definitions were not found")
    env = {"np": np, "TIE": 1e-9}
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), "exec"), env)
    return env


class MotifGuardTests(unittest.TestCase):
    def setUp(self):
        self.A = np.array([[1., 0., 0.], [.8, 1., 0.], [.6, .75, 1.]])
        self.E = {(0, 1), (1, 2), (0, 2)}
        self.target = (0, 2)

    def rule(self, A, E, sd):
        return unc_rule_guarded(A, E, sd, 2., .5, gap_fn=LEGACY["gap_edge"])

    def test_archived_missing_band_deletes_essential_edge(self):
        essential = self.A.copy()
        essential[2, 0] = .68
        sdf = LEGACY["bootstrap_sd_fn"]([essential, essential])
        self.assertEqual(sdf(self.target, self.E), 1e9)
        E, decisions = LEGACY["unc_rule"](essential, self.E, sdf, 2., .5)
        self.assertEqual(decisions[self.target], "remove")
        self.assertNotIn(self.target, E)

    def test_missing_band_abstains_and_keeps_essential_edge(self):
        essential = self.A.copy()
        essential[2, 0] = .68
        sdf = bootstrap_sd_fn_guarded([essential, essential], gap_fn=LEGACY["gap_edge"])
        self.assertTrue(np.isnan(sdf(self.target, self.E)))
        E, decisions = self.rule(essential, self.E, sdf)
        self.assertEqual(decisions[self.target], "abstain")
        self.assertIn(self.target, E)

    def test_nonfinite_negative_and_legacy_sentinel_abstain(self):
        for invalid in [np.nan, np.inf, -np.inf, -1., 1e9]:
            with self.subTest(sd=invalid):
                E, decisions = self.rule(self.A, self.E, lambda e, E: invalid)
                self.assertEqual(decisions[self.target], "abstain")
                self.assertIn(self.target, E)

    def test_three_finite_draws_preserve_sample_sd(self):
        draws = [self.A.copy() for _ in range(3)]
        draws[0][2, 0] = .57
        draws[2][2, 0] = .65
        old = LEGACY["bootstrap_sd_fn"](draws)
        new = bootstrap_sd_fn_guarded(draws, gap_fn=LEGACY["gap_edge"])
        self.assertEqual(old(self.target, self.E), new(self.target, self.E))

    def test_finite_draw_count_after_filtering(self):
        invalid = np.eye(3)
        sdf = bootstrap_sd_fn_guarded([self.A, self.A, invalid, invalid], gap_fn=LEGACY["gap_edge"])
        self.assertTrue(np.isnan(sdf(self.target, self.E)))

    def test_exact_redundant_edge_removed_support_preserved(self):
        E, decisions = self.rule(self.A, self.E, lambda e, E: 0.)
        self.assertEqual(E, {(0, 1), (1, 2)})
        self.assertEqual(decisions[self.target], "remove")

    def test_exact_essential_edge_retained(self):
        essential = self.A.copy()
        essential[2, 0] = .68
        E, decisions = self.rule(essential, self.E, lambda e, E: 0.)
        self.assertEqual(E, self.E)
        self.assertEqual(decisions[self.target], "retain")

    def test_unretained_two_hop_support_not_used(self):
        E0 = self.E - {(1, 2)}
        E, decisions = self.rule(self.A, E0, lambda e, E: 0.)
        self.assertEqual(E, E0)
        self.assertEqual(decisions[self.target], "retain")

    def test_three_arc_path_missed_by_archived_gap_is_detected_explicitly(self):
        E = {(0, 1), (1, 2), (2, 3), (0, 3)}
        A = np.eye(4)
        A[3, 0] = .54
        self.assertEqual(LEGACY["gap_edge"](A, (0, 3), E), (np.inf, None))
        weights = {(0, 1): .8, (1, 2): .75, (2, 3): .9, (0, 3): .54}
        gap, alt = explicit_weight_path_diagnostic(.54, 1., (0, 3), E, weights)
        self.assertAlmostEqual(gap, 0.)
        self.assertAlmostEqual(alt, .54)
        _, missing = explicit_weight_path_diagnostic(.54, 1., (0, 3), E - {(1, 2)}, weights)
        self.assertIsNone(missing)

    def test_closed_coefficients_are_not_retained_structural_weights(self):
        # Full graph had 0->2->1 (weights .9,.9), plus 0->1 (.2),
        # 1->3 (.9) and 0->3 (.4). Its closed coefficient is .729.
        # Retained graph omits both arcs through node 2. Its alternative
        # 0->1->3 has coefficient .18, although A[1,0] remains .81.
        A = np.eye(4)
        A[2, 0] = .9
        A[1, 2] = .9
        A[1, 0] = .81
        A[3, 1] = .9
        A[3, 2] = .81
        A[3, 0] = .729
        E = {(0, 1), (1, 3), (0, 3)}
        legacy_gap, _ = LEGACY["gap_edge"](A, (0, 3), E)
        self.assertAlmostEqual(legacy_gap, 0.)
        gap, alt = explicit_weight_path_diagnostic(
            .729, 1., (0, 3), E, {(0, 1): .2, (1, 3): .9, (0, 3): .4})
        self.assertAlmostEqual(alt, .18)
        self.assertGreater(gap, 1.)

    def test_explicit_weights_missing_or_cyclic_graph_rejected(self):
        with self.assertRaises(ValueError):
            explicit_weight_path_diagnostic(.6, 1., self.target, self.E, {})
        E = self.E | {(2, 0)}
        weights = {e: .8 for e in E}
        with self.assertRaises(ValueError):
            explicit_weight_path_diagnostic(.6, 1., self.target, E, weights)

    def test_valid_band_decisions_match_archived_policy(self):
        for direct in [.54, .60, .62, .68]:
            for sd in [0., .02, .10]:
                with self.subTest(direct=direct, sd=sd):
                    A = self.A.copy()
                    A[2, 0] = direct
                    sdf = lambda e, E: sd
                    expected = LEGACY["unc_rule"](A, self.E, sdf, 2., .5)
                    self.assertEqual(self.rule(A, self.E, sdf), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", type=Path, required=True)
    args, test_args = parser.parse_known_args()
    LEGACY = load_archived_functions(args.legacy)
    print("ARCHIVED_SOURCE_SHA256", hashlib.sha256(args.legacy.read_bytes()).hexdigest(), flush=True)
    unittest.main(argv=[sys.argv[0]] + test_args, verbosity=2)
