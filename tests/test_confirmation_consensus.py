import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_consensus as f


class TestConsensus(unittest.TestCase):
    def test_hold(self):
        lag = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2])
        count = np.array([2, 4, 1, 0, 3, 4, 2, 4, 0])
        votes = np.arange(4)[:, None, None] < count
        a, dec = f.decisions(votes, lag)
        np.testing.assert_array_equal(a[0], count)
        np.testing.assert_array_equal(dec[-1, 0], [1, 0, 0, 1, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(dec[0, 0], count != 4)
        for k in range(len(count)):
            v = votes.copy()
            v[:, :, k:] = ~v[:, :, k:]
            np.testing.assert_array_equal(
                f.decisions(v, lag)[1][:, :, :k], dec[:, :, :k]
            )

    def test_held_out(self):
        stats = np.zeros((4, 6, 14, 15))
        stats[:, :, :, 14] = np.arange(4)[:, None, None]
        before = f.train(stats, 1)
        stats[1] = np.nan
        np.testing.assert_array_equal(before, f.train(stats, 1))
        np.testing.assert_allclose(before[:, 0, 0], [100, 100, 60, 40])

    def test_first(self):
        with self.assertRaises(ValueError):
            f.decisions(np.array([0, 0, 1, 1], bool).reshape(4, 1, 1), np.array([2]))
