import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_frequency as m
import rtm_carry_online_budget_confirmation_source_probe_score as probe


class Frequency(unittest.TestCase):
    def test_batched_replay_against_probe_score(self):
        self.assertEqual(m.FIELDS, probe.FIELDS)
        rng = np.random.default_rng(5652)
        draws = rng.integers(0, 10, size=(2, 4, 7, 2))
        draws[0, 0, :, 1] = 0
        draws[0, 1, :, 0] = 0
        fitted, actual, cost = [0.32, 0.61], [0.29, 0.47], 0.003
        for prevalence in (0, 0.23, 0.5, 0.81, 1):
            law = rng.random((7, 3, 2))
            law *= np.array([1 - prevalence, prevalence]) / law.sum((0, 1))
            p, scores = m.evaluate(draws, prevalence, fitted, actual, cost)
            self.assertEqual(p.shape, (2, 4))
            self.assertEqual(scores.shape, (2, 4, 3))
            self.assertEqual(scores.dtype, np.float64)
            self.assertEqual(p[0, 0], 0)
            self.assertEqual(p[0, 1], 1)
            for idx in np.ndindex(p.shape):
                sample = draws[idx]
                rate = sample[:, 1].sum() / sample.sum()
                self.assertAlmostEqual(p[idx], np.clip((rate - 0.32) / 0.29, 0, 1))
                ref = probe.evaluate(law, np.full(7, p[idx]), fitted, actual, cost, 1.0)
                np.testing.assert_allclose(scores[idx], ref, atol=1e-14, rtol=0)

    def test_action_uses_only_counts_and_fitted_rates(self):
        draws = np.array([[2, 1], [1, 1], [3, 2]])
        fitted = [0.2, 0.8]
        p, a = m.evaluate(draws, 0.2, fitted, [0, 1], 0.001)
        other, b = m.evaluate([[6, 4]], 0.8, fitted, [1, 0], 0.001)
        self.assertEqual(p.shape, ())
        self.assertEqual(a.shape, (3,))
        self.assertAlmostEqual(p, 1 / 3)
        self.assertEqual(p, other)
        self.assertEqual(a[2], 1)
        self.assertEqual(a[2], b[2])
        self.assertNotEqual(a[0], b[0])
        self.assertLess(a[1], b[1])

    def test_strict_tie_and_reversed_rates(self):
        args = [[1, 1]], 0.5, [0.25, 0.75], [0.25, 0.75]
        _, tied = m.evaluate(*args, 0.0625)
        np.testing.assert_array_equal(tied, [0.25, 0.25, 0])
        _, lower = m.evaluate(*args, np.nextafter(0.0625, 0))
        self.assertEqual(lower[2], 1)
        p, _ = m.evaluate([[3, 1]], 0.2, [0.75, 0.25], [0.1, 0.9], 0.01)
        self.assertEqual(p, 1)

    def test_reject_invalid_inputs(self):
        args = [[[3, 1]], 0.5, [0.1, 0.4], [0.1, 0.4], 0.001]
        for i, value in (
            (0, [1, 2]),
            (0, [[1, 2, 3]]),
            (0, [[[1, 1]], [[0, 0]]]),
            (0, [[-1, 3]]),
            (0, [[1, 1.5]]),
            (0, [[2, np.inf]]),
            (0, [[np.nan, 1]]),
            (1, 1.1),
            (1, [0.2]),
            (2, [0.1, 0.1]),
            (2, [0.1, 1]),
            (3, [np.nan, 0.9]),
            (3, [0.1]),
            (4, -1),
            (4, np.nan),
        ):
            trial = args.copy()
            trial[i] = value
            with self.subTest(i=i), self.assertRaises(ValueError):
                m.evaluate(*trial)


if __name__ == "__main__":
    unittest.main()
