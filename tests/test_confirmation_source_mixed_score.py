import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_mixed_score as m
import rtm_carry_online_budget_confirmation_source_probe_score as probe


class MixedScore(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5654)
        self.law = self.rng.random((17, 3, 2))
        self.law /= self.law.sum()
        self.actual = [0.1, 0.31]
        self.cost = 0.0015

    def test_prior_update_matches_class_conditional_likelihoods(self):
        low = np.array([0, 0.6, 0.2, 0.2])
        high = np.array([0.4, 0.5, 0.1, 0])
        balanced = high / (low + high)
        prior = np.array([0.23, 0.5, 0.86])[:, None]
        updated = m.adjust(balanced, prior)
        self.assertEqual(updated.shape, (3, 4))
        expected = prior * high / (prior * high + (1 - prior) * low)
        np.testing.assert_allclose(updated, expected, rtol=1e-15, atol=0)
        np.testing.assert_array_equal(updated[1], balanced)
        np.testing.assert_allclose(m.adjust(0.5, prior), prior)

    def test_replays_probe_score_across_chunks_and_broadcast_rates(self):
        self.assertEqual(m.FIELDS, probe.FIELDS)
        p = self.rng.random((3, 4, len(self.law))).transpose(1, 0, 2)
        p[0, 0, :3] = [0, 1, 0.5]
        for rates in (
            np.array([0.26, 0.38]),
            self.rng.uniform(0.05, 0.95, size=(4, 1, 2)),
            self.rng.uniform(0.05, 0.95, size=(4, 3, 2)),
        ):
            with patch.object(m, "CHUNK_ELEMENTS", 5 * len(self.law)):
                got = m.evaluate(self.law, p, rates, self.actual, self.cost)
            self.assertEqual(got.shape, (4, 3, 3))
            self.assertEqual(got.dtype, np.float64)
            pairs = np.broadcast_to(rates, (4, 3, 2))
            for idx in np.ndindex(p.shape[:-1]):
                ref = probe.evaluate(
                    self.law, p[idx], pairs[idx], self.actual, self.cost, 1
                )
                np.testing.assert_allclose(got[idx], ref, atol=1e-14, rtol=0)
            contiguous = m.evaluate(self.law, p.copy(), rates, self.actual, self.cost)
            np.testing.assert_array_equal(contiguous, got)

    def test_strict_tie_no_batch_and_empty_batch(self):
        rates = [0.25, 0.75]
        p = np.full(34, 0.5)[::2]
        score = m.evaluate(self.law, p, rates, self.actual, 0.0625)
        np.testing.assert_allclose(score, [0.25, 0.25, 0], rtol=0, atol=1e-15)
        free = np.nextafter(0.0625, 0)
        batch = np.broadcast_to(p, (2, 17))
        with patch.object(m, "CHUNK_ELEMENTS", 1):
            result = m.evaluate(self.law, batch, [rates, [0.4, 0.4]], [1, 0], free)
        np.testing.assert_allclose(result[:, 2], [1, 0], rtol=0, atol=1e-15)
        self.assertEqual(
            m.evaluate(self.law, batch[:0], rates, self.actual, free).shape, (0, 3)
        )

    def test_invalid_inputs(self):
        for p, prior in (
            (-1, 0.5),
            (np.nan, 0.5),
            (1.2, 0.5),
            (0.5, 0),
            (0.5, 1),
            (0.5, np.nan),
        ):
            with self.assertRaises(ValueError):
                m.adjust(p, prior)
        p = np.full((2, 17), 0.5)
        args = [self.law, p, [0.3, 0.4], self.actual, self.cost]
        for i, value in (
            (0, self.law * 2),
            (0, self.law[:, :2]),
            (1, p[:, 1:]),
            (1, p * np.nan),
            (1, p - 1),
            (2, np.full((3, 2), 0.2)),
            (2, [0.2]),
            (2, [0.3, 1]),
            (3, [0.2, np.nan]),
            (4, -0.1),
            (4, np.nan),
        ):
            trial = args.copy()
            trial[i] = value
            with self.subTest(i=i), self.assertRaises(ValueError):
                m.evaluate(*trial)


if __name__ == "__main__":
    unittest.main()
