import unittest

import numpy as np
import rtm_carry_online_budget_repair_attribution as trial


class TestAttribution(unittest.TestCase):
    def test_ties_and_dependence(self):
        x = np.array([1.0, 2.0, 1.0, np.inf])
        y = np.array([2.0, 1.0, 2.0, np.inf])
        a = np.arange(5.0)
        res = trial.joint_accept(x, y, a, a)
        np.testing.assert_array_equal(res, [0, 0, 0, 0.75, 0.75])

    def test_direct_enumeration(self):
        rng = np.random.default_rng(15)
        w = rng.random((4, 3))
        w *= 16 / w.sum()
        x, y = rng.integers(1, 4, (2, 4, 3, 3, 4))
        x[..., 3] = 1 + (x[..., 3] % 2)
        y[..., 3] = 1 + (y[..., 3] % 2)
        u, v = rng.integers(0, 4, (2, 8))
        expected = np.zeros(3)
        for a, b in zip(u, v, strict=True):
            for (h, f), weight in np.ndenumerate(w):
                for j, prob in enumerate([0.8, 0.1, 0.1]):
                    left = x[h, f, j, 3] if x[h, f, j, 2] > a else 0
                    right = y[h, f, j, 3] if y[h, f, j, 2] > b else 0
                    choice = left if left == right else 0
                    false = int(j == 0 and choice != 0)
                    good = int(j != 0 and choice + j == 3)
                    expected += (
                        np.array([good - false, false, good])
                        * prob
                        * weight
                        / 16
                        / len(u)
                    )
        np.testing.assert_allclose(
            trial.integrate(w, 0.2, x, y, u, v), expected, atol=1e-14
        )

    def test_no_current_or_future_proposals(self):
        params = (
            np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.2, 0.3, 0.4]]),
            0.2,
            0.6,
            np.arange(161),
        )
        x = np.zeros((trial.old.TRIALS, 256, 4))
        a = trial.thresholds(x, params)
        x[:, 128:] = 1
        b = trial.thresholds(x, params)
        np.testing.assert_array_equal(a[:, :9], b[:, :9])
        self.assertTrue((a[:, 9:] != b[:, 9:]).any())
