import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_side as trial


class TestSides(unittest.TestCase):
    def test_separate(self):
        ix = np.array([[0] * 8, [0] * 8, list(range(8))])
        p = np.array([0.75, 0.25, 0.75, 0.5, 0.5, 0.25, 0.25, 0.75])
        q = p + np.array([0.125, -0.125, 0.125, 0.125, -0.125, 0, 0.125, -0.125])
        state, changed = trial.features(ix, p, (q - p)[None])
        np.testing.assert_array_equal(state[2], [[0, 0, 3, 0, 1, 0, 1, 1]])
        np.testing.assert_array_equal(state[1], [[0, 3, 3, 0, 0, 0, 1, 2]])
        np.testing.assert_array_equal(changed, [[0, 1, 1, 0, 0, 0, 0, 1]])
        other, c = trial.features(ix, 1 - p, ((1 - q) - (1 - p))[None])
        np.testing.assert_array_equal(state, other)
        np.testing.assert_array_equal(changed, c)

    def test_time(self):
        gen = np.random.default_rng(5483)
        ix = np.array([[1] * 24, [0] * 10 + [1] * 14, list(range(24))])
        p = gen.random(24)
        d = gen.random((3, 24)) - p
        old, change = trial.features(ix, p, d)
        p[15:] = 1 - p[15:]
        d[:, 15:] *= -1
        now, c = trial.features(ix, p, d)
        np.testing.assert_array_equal(old[..., :15], now[..., :15])
        np.testing.assert_array_equal(change[:, :15], c[:, :15])

    def test_fold(self):
        x = np.ones((4, 2, 3, 6, 8, 2))
        x[1] = np.nan
        np.testing.assert_array_equal(trial.fold(x, 1), 1)
        with self.assertRaises(ValueError):
            trial.fold(x, 2)
