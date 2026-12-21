"""Source drift is latent at inspection time. Only resolved-case counts are given."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_focus_audit as audit

direct = audit.direct
history = audit.history
drift = audit.drift


class TestSourceDrift(unittest.TestCase):
    def test_majority_without_source_access(self):
        for r in drift.GRID:
            self.assertAlmostEqual(audit.hit(r), history.hits(r))
        self.assertAlmostEqual(audit.hit(0), 0.7376)
        self.assertAlmostEqual(audit.hit(0.5), 0.5)

    def test_reliability_not_target_changes(self):
        ctx = np.array([[0, 1, 5, e, k] for e, k in np.ndindex(2, 5)])
        (keep, ignore, rev), flipped = drift.maps(ctx)
        np.testing.assert_array_equal(keep, np.arange(len(ctx)))
        np.testing.assert_array_equal(ctx[rev, :4], ctx[:, :4])
        np.testing.assert_array_equal(ctx[ignore, 4], 2)
        np.testing.assert_array_equal(ctx[flipped, 3], 1 - ctx[:, 3])
        np.testing.assert_array_equal(ctx[flipped, 4], ctx[:, 4])
        np.testing.assert_array_equal(rev[rev], keep)

    def test_informative_history_and_neutral_tie(self):
        for n in (8, 32):
            posterior = history.infer(n, drift.GRID)
            mean = [direct.exact_mean(n, i) for i in range(n + 1)]
            self.assertEqual(mean[n // 2], Fraction(1, 2))
            self.assertEqual(posterior["action"][n // 2], 1)
            for i in range(n + 1):
                self.assertEqual(mean[i] + mean[n - i], 1)
                self.assertAlmostEqual(float(mean[i]), posterior["mean"][i])
                self.assertEqual(posterior["action"][i] + posterior["action"][n - i], 2)
            self.assertTrue(all(mean[i] > mean[i + 1] for i in range(n)))
            np.testing.assert_allclose(
                posterior["choice"][::-1, ::-1], posterior["choice"]
            )

    def test_posterior_uses_one_rule_for_all_populations(self):
        stable = np.array([[[3, 1], [0, 2]]])
        switched = np.array([[[-3, -1], [0, 2]]])
        mask, sign = direct.decision(stable, switched, Fraction(1, 2))
        np.testing.assert_array_equal(mask, [[False, True]])
        np.testing.assert_array_equal(sign, [[[0, 0], [0, 1]]])
        mask, _ = direct.decision(stable, switched, Fraction(1, 4))
        np.testing.assert_array_equal(mask, [[True, True]])

    def test_fixed_comparator_cannot_switch_per_environment(self):
        fixed = np.array([[[[0.69, 0.60, 0.54], [0.54, 0.60, 0.69]]]])
        adapt = np.array([[[[0.63, 0.63]]]])
        delta, _, _, checks = direct.adapt.gates(adapt, fixed)
        self.assertAlmostEqual(delta.item(), 0.015)
        np.testing.assert_array_equal(checks, [[[[True, True, False]]]])
