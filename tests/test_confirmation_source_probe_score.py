import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_probe_score as m
import rtm_carry_online_budget_confirmation_source_strength as old


class ProbeScore(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(163)
        self.p = self.rng.random(41)
        self.p[:3] = (0, 1, 0.5)
        self.fitted = np.array([0.18, 0.25])
        self.actual = np.array([0.13, 0.27])
        self.cost = 0.0015

    def law(self, paths):
        joint = self.rng.random((len(self.p), paths, 2))
        joint /= joint.sum()
        return joint

    def test_replays_all_three_r5636_metrics_at_arbitrary_strength(self):
        self.assertEqual(m.FIELDS, old.FIELDS[:3])
        levels = self.rng.random((2, 3, 4))
        levels[0, 0] = [1, 0.5, 0, 1]
        levels[1, 2] = levels[0, 0]
        for paths in (3, 5):
            joint = self.law(paths)
            args = self.fitted, self.actual, self.cost
            with patch.object(m, "CHUNK_ELEMENTS", 2 * len(self.p)):
                scores = m.evaluate(joint, self.p, *args, levels)
            self.assertEqual(scores.shape, (*levels.shape, 3))
            fixed, _ = old.measure(joint, self.p, *args)
            np.testing.assert_allclose(
                scores[0, 0, :3], fixed[:, 0, :3], rtol=0, atol=1e-14
            )
            np.testing.assert_array_equal(scores[0, 0], scores[1, 2])
            for index in np.ndindex(levels.shape):
                value = levels[index]
                p = self.p if value == 1 else 0.5 + value * (self.p - 0.5)
                ref, _ = old.measure(joint, p, *args)
                np.testing.assert_allclose(
                    scores[index], ref[0, 0, :3], rtol=0, atol=1e-14
                )

    def test_tie_scalar_and_zero_information(self):
        joint = self.law(3)
        args = joint, self.p, [0.25, 0.75], self.actual
        tie = m.evaluate(*args, 0.0625, 0)
        np.testing.assert_allclose(tie, [0.25, 0.25, 0], rtol=0, atol=1e-15)
        lower = m.evaluate(*args, np.nextafter(0.0625, 0), 0)
        self.assertAlmostEqual(lower[2], 1.0)
        values = m.evaluate(joint, self.p, [0.2, 0.2], [0, 1], 0, [0, 0.5, 1])
        np.testing.assert_array_equal(values[:, 2], 0)
        np.testing.assert_array_equal(values[:, 0], values[:, 1])
        self.assertEqual(m.evaluate(*args, 0, np.zeros((1, 0))).shape, (1, 0, 3))

    def test_actual_rates_only_weight_outcomes(self):
        # A fitted test with reversed real labels is harmful despite its apparent gain.
        joint = np.full((1, 5, 2), 0.1)
        args = joint, [0.5], [0.25, 0.75]
        right = m.evaluate(*args, [0, 1], 0.01, 1)
        wrong = m.evaluate(*args, [1, 0], 0.01, 1)
        np.testing.assert_allclose(right, [0.25, 0.0625 + 0.01, 1])
        np.testing.assert_allclose(wrong, [0.25, 0.5625 + 0.01, 1])

    def test_reject_bad_denominators_and_domain_errors(self):
        joint = self.law(5)
        args = [joint, self.p, self.fitted, self.actual, self.cost, [0, 1]]
        bad = joint.copy()
        bad[:, 0] += bad[:, 1]
        bad[:, 1] = 0
        for i, value in (
            (0, joint / 2),
            (0, bad),
            (0, self.law(4)),
            (1, self.p[:, None]),
            (1, self.p + 1),
            (2, [0, 0.6]),
            (2, [0.1, 1]),
            (2, [np.nan, 0.2]),
            (3, [0.1, -0.2]),
            (3, [0.3]),
            (4, [0.1]),
            (4, 1),
            (4, np.nan),
            (5, [1.1]),
            (5, -0.1),
            (5, [np.nan]),
        ):
            trial = args.copy()
            trial[i] = value
            with self.subTest(i=i), self.assertRaises(ValueError):
                m.evaluate(*trial)


if __name__ == "__main__":
    unittest.main()
