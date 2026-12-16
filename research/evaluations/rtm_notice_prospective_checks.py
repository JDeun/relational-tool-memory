"""Timing, normalization, restoration and frozen predicted paths for the notice study."""

import unittest
from itertools import product

import numpy as np
import rtm_notice_prospective as trial


class ProspectiveTests(unittest.TestCase):
    def test_hidden_path_sum(self):
        rates = (0.1, 0.5, 0.9)
        u = np.array([0.1, 0.9, 0.9, 0.8, 0.5])
        weights = []
        for path in product(rates, repeat=len(u)):
            p = 1 / 3
            for old, new, a in zip(path[:-1], path[1:], u[:-1], strict=True):
                p *= (old * a + (1 - old) * (1 - a)) * ((7 / 8) * (old == new) + 1 / 24)
            weights.append([p, p * path[-1]])
        z, m = np.sum(weights, axis=0)
        result = trial.method.learn(u[None])
        self.assertAlmostEqual(result["switching"][0, -1], m / z)
        self.assertAlmostEqual(result["adaptive"][0, -1], 0.5 + 0.75 * (m / z - 0.5))

    def test_retraction_and_timing(self):
        x = np.random.default_rng(79502).random((64, 32))
        old = trial.method.learn(x)
        removed = x.copy()
        removed[:, 9] = 0.5
        adjusted = trial.method.learn(removed)
        removed[:, 9] = x[:, 9]
        restored = trial.method.learn(removed)
        for k, h in old.items():
            np.testing.assert_array_equal(h[:, :10], adjusted[k][:, :10])
            self.assertTrue(np.any(h[:, 10] != adjusted[k][:, 10]))
            np.testing.assert_array_equal(h, restored[k])
        self.assertTrue(((old["adaptive"] >= 0.2) & (old["adaptive"] <= 0.8)).all())

    def test_schedule(self):
        order, swap, u, relative, rates = trial.schedules()
        self.assertEqual(len(np.unique(order, axis=0)), 512)
        np.testing.assert_array_equal(order[:512], order[512:])
        np.testing.assert_array_equal(swap[:512], ~swap[512:])
        np.testing.assert_array_equal(u[:512], u[512:])
        np.testing.assert_array_equal(relative[:512], relative[512:])
        np.testing.assert_array_equal(rates["drop"] + rates["recovery"], np.ones_like(u))
        self.assertTrue(np.all(((relative >= 0) & (relative < 8)).sum(1) == 8))
        self.assertEqual(set(-relative[:, 0]), set(range(8, 25)))

    def test_future_rows_and_target_free(self):
        x = np.zeros((32, 2, 64, 4))
        x[..., 0] = 1
        x[..., 2:] = 0.5
        first = list(trial.forecasts(x))
        x[:, :, -1, 3] = 0.9
        for (k, p, *_), (name, after, *_) in zip(first, trial.forecasts(x), strict=True):
            self.assertEqual(k, name)
            np.testing.assert_allclose(p["adaptive"], 0.5, atol=1e-12, rtol=0)
            for key in p:
                np.testing.assert_array_equal(p[key][:, 0], after[key][:, 0])
            self.assertTrue(np.any(p["adaptive"][:, 1] != after["adaptive"][:, 1]))


if __name__ == "__main__":
    unittest.main()
