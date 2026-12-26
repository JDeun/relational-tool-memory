import unittest

import numpy as np
import rtm_carry_online_budget_observable_limit as trial


class TestObservable(unittest.TestCase):
    def test_key(self):
        x = np.zeros((4, 43))
        x[:, 1] = 1
        x[:, 4] = [0, 7, 8, 9]
        x[:, 8] = 0.25
        x[:, 10] = [0.1, 0.25, 0.26, 0.26]
        fixed = np.full(4, 0.5)
        pred = np.array([[0.5] * 4, [0.25] * 4, [0.75] * 4])
        k = trial.index(x, fixed, pred)
        np.testing.assert_array_equal(k % 8, [[0, 0, 6, 6], [0, 0, 6, 6], [1, 1, 7, 7]])
        x[:, 11:] = 7
        np.testing.assert_array_equal(k[::-1], trial.index(x, fixed, pred[::-1]))
        x[0, 4] = -1
        with self.assertRaises(ValueError):
            trial.index(x, fixed, pred)

    def test_recombine(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(3, 2, 576))
        for mask in (1, 2, 4):
            y = trial.collapse(x, mask).reshape(3, 2, 72, 2)
            np.testing.assert_allclose(y.sum(-1), trial.collapse(x, 0), atol=1e-14)
            np.testing.assert_allclose(
                y[..., 1],
                x.reshape(3, 2, 72, 8)[..., (np.arange(8) & mask) > 0].sum(-1),
            )
        np.testing.assert_array_equal(x, trial.collapse(x, 7))
        with self.assertRaises(ValueError):
            trial.collapse(x, 3)
