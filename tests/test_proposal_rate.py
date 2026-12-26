import unittest

import numpy as np

from research.runtime.rtm_proposal_rate import estimate, select


class RateTest(unittest.TestCase):
    def test_delay_and_window(self):
        z = np.array([[0.25, 0, 0, 0, 0, 1]])
        r = estimate(z, 0, 0.5)
        np.testing.assert_allclose(r, [[0, 0.5, 0.25, 1 / 6, 0.125, 0]])
        z[:, -1] = 0
        np.testing.assert_array_equal(estimate(z, 0, 0.5), r)
        z[0, 2] = 1
        np.testing.assert_array_equal(estimate(z, 0, 0.5)[:, :3], r[:, :3])
        np.testing.assert_array_equal(estimate(z, 0.5, 0.4), np.zeros_like(r))

    def test_inversion_and_clipping(self):
        z = np.array([[0.0, 0.4, 0.8], [1.0, 1.0, 1.0]])
        np.testing.assert_allclose(estimate(z, 0.1, 0.5), [[0, 0, 0.25], [0, 1, 1]])

    def test_ties(self):
        np.testing.assert_array_equal(
            select([0, 0.5, 1], [[0, 0.3], [0, 0.3]]), [0, 1, 1]
        )
        np.testing.assert_array_equal(
            select([0, 0.01, 0.1], [[0.001, 0.2], [0.009, 0.5]]), [0, 1, 2]
        )

    def test_failures(self):
        with self.assertRaises(ValueError):
            estimate([[np.nan]], 0, 1)
        with self.assertRaises(ValueError):
            select([0.4], [[0, 0]])

    def test_perfect_suggestion_is_delayed(self):
        import rtm_carry_online_budget_proposal_rate as exp

        v = np.zeros((512, 9, 3, 2), np.int8)
        v[:, :, 1, 1] = 2
        v[:, :, 2, 1] = 1
        ids, paths, _, _ = exp.draw(np.ones((512, 9)), 42)
        self.assertEqual(ids.shape, (512, 256))
        np.testing.assert_array_equal(
            ids // 32, np.broadcast_to(np.repeat(np.arange(16), 16), ids.shape)
        )
        sample = ids, paths, np.zeros_like(ids), np.full_like(ids, 2)
        rows = exp.simulate(v, sample, (0, 1, [[0, 0], [0, 1]]), (1.0, 1.0))
        self.assertAlmostEqual(rows[0, 4], 15 / 16)
        self.assertAlmostEqual(rows[0, 7], -1 / 16)
        self.assertAlmostEqual(rows[1, 4], 1.0)
