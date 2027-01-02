import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_temporal as f


class TestTemporal(unittest.TestCase):
    def test_time(self):
        d = np.array([[1, 0, -1, 0, -1, -1, 1, -1, -1, 1, 1, 1]])
        ix = np.array([[0] * 10 + [1, 1], [0] * 9 + [1, 0, 0], list(range(12))])
        result = f.states(d, ix)
        np.testing.assert_array_equal(result, [[0, 0, 1, 0, 2, 3, 1, 1, 2, 0, 0, 3]])
        order = np.random.default_rng(5482).permutation(d.shape[-1])
        np.testing.assert_array_equal(
            f.states(d[:, order], ix[:, order]), result[:, order]
        )
        for k in range(12):
            changed = d.copy()
            changed[:, k:] *= -1
            np.testing.assert_array_equal(f.states(changed, ix)[:, :k], result[:, :k])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            f.states(np.ones((3, 2)), np.zeros((3, 2), int))

    def test_holdout(self):
        x = np.random.default_rng(1).random((4, 2, 3, 32, 3))
        before = f.fold(x, 1)
        x[1] = np.nan
        np.testing.assert_array_equal(before, f.fold(x, 1))
        np.testing.assert_array_equal(before[..., 0, 0:4], before[..., 0, 12:16])
        np.testing.assert_array_equal(before[..., 3, ::4], before[..., 3, 3::4])
        self.assertEqual([len(np.unique(g)) for g in f.GROUPS], [8, 2, 4, 8])
