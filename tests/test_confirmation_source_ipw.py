import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_ipw as m
import rtm_carry_online_budget_confirmation_source_probe_fit as old


class SelectiveProbes(unittest.TestCase):
    def setUp(self):
        self.counts = np.array([[6, 1, 1], [2, 3, 3]])
        self.selected = np.zeros((3, 2, 3, 2), dtype=int)
        self.selected[0, 0, 0, 0] = 1
        self.selected[0, 1, 2, 1] = 3
        self.selected[1, 0, 0] = [1, 1]
        self.selected[1, 0, 1, 1] = 1
        self.selected[1, 1, 1, 0] = 1
        self.selected[2, 0, 0] = [3, 1]
        self.p = np.array([[0.25, 0.5, 0.75], [0.75, 0.5, 0.25], [0.5] * 3, [1] * 3])
        self.fitted = np.array([0.125, 0.625])

    def test_designs_against_expanded_replies(self):
        self.assertEqual(
            m.DESIGNS, ("highIPW", "highNaive", "lowIPW", "lowNaive", "uniform")
        )
        self.assertEqual(m.FIELDS, old.FIELDS)
        # Different budgets in the same batch, with repeated grid rows.
        scale = np.array([[1, 2], [7, 10]])
        counts = scale[..., None, None] * self.counts
        selected = scale[..., None, None, None, None] * self.selected
        out = m.estimate(counts, selected, self.p, self.fitted)
        self.assertEqual(out.shape, (2, 2, 5, 4, 3))
        self.assertEqual(out.dtype, np.float64)
        for j, (design, weights) in enumerate(
            [(0, [8, 8 / 3]), (0, [4, 4]), (1, [8 / 3, 8]), (1, [4, 4]), (2, [4, 4])]
        ):
            for i, delta in enumerate(self.p - 0.5):
                a = np.mean(np.repeat(delta**2, self.counts.sum(0)))
                b = 0.0
                for (h, x, bit), count in np.ndenumerate(self.selected[design]):
                    for _ in range(count):
                        b += weights[h] * delta[x] * (bit - 0.375) / 0.5 / 16
                expected = [a, b, np.clip(b / a, 0, 1) if a else 0]
                np.testing.assert_allclose(
                    out[..., j, i, :], np.broadcast_to(expected, (2, 2, 3)), atol=1e-15
                )

    def test_stratum_constant_signal_recovers_fully_observed_moment(self):
        # All replies in the low stratum are 0 and in the high stratum 1.
        counts = np.array([[8, 0], [0, 8]])
        full = counts.T
        selected = np.zeros((3, 2, 2, 2))
        selected[:, 0, 0, 0] = [1, 3, 2]
        selected[:, 1, 1, 1] = [3, 1, 2]
        p = np.array([[0.625, 0.75]])
        out = m.estimate(counts, selected, p, [0, 1])
        ref = old.estimate(full, p, [0, 1])
        for j in (0, 2, 4):
            np.testing.assert_allclose(out[j], ref)
        self.assertGreater(out[1, 0, 1], ref[0, 1])
        self.assertLess(out[3, 0, 1], ref[0, 1])
        self.assertEqual(out[1, 0, 2], 1)
        self.assertEqual(out[3, 0, 2], 0)
        self.assertAlmostEqual(ref[0, 2], 0.8)

    def test_r5637_guards(self):
        args = self.counts, self.selected, self.p
        forward = m.estimate(*args, self.fitted)
        reverse = m.estimate(*args, self.fitted[::-1])
        flat = m.estimate(*args, [0.3, 0.3])
        np.testing.assert_array_equal(forward[:, 2], 0)
        np.testing.assert_array_equal(reverse[..., 1], -forward[..., 1])
        np.testing.assert_array_equal(reverse[..., 2], 0)
        np.testing.assert_array_equal(flat[..., 1:], 0)
        np.testing.assert_array_equal(flat[..., 0], forward[..., 0])

    def test_invalid_counts_shapes_and_probabilities(self):
        args = [self.counts, self.selected, self.p, self.fitted]
        excess = self.selected.copy()
        excess[2, 0, [0, 1]] = [[2, 0], [1, 1]]
        bad_uniform = self.selected.copy()
        bad_uniform[2] = 0
        for index, bad in (
            (0, self.counts[:1]),
            (0, self.counts * [[1], [2]]),
            (0, self.counts * 0),
            (0, self.counts + 0.25),
            (0, self.counts * np.inf),
            (1, self.selected[:, 0]),
            (1, self.selected[[1, 0, 2]]),
            (1, excess),
            (1, bad_uniform),
            (1, self.selected - 1),
            (1, self.selected * np.nan),
            (2, self.p[:, :-1]),
            (2, self.p[0]),
            (2, self.p + 1),
            (2, self.p * np.nan),
            (3, [0.1]),
            (3, [0.2, np.nan]),
            (3, [-0.1, 0.1]),
        ):
            trial = args.copy()
            trial[index] = bad
            with self.subTest(index=index), self.assertRaises(ValueError):
                m.estimate(*trial)


if __name__ == "__main__":
    unittest.main()
