"""R2666 regression checks for history separation, projection and exact ties."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_calibrate_score as run

fit = run.fit


class Calibration(unittest.TestCase):
    def test_partition(self):
        ids = fit.partition()
        self.assertEqual(ids.shape, (8, 16))
        np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(128))

    def test_sufficient_statistics(self):
        rng = np.random.default_rng(408)
        a = rng.normal(size=(8, 50, 8))
        b = rng.normal(size=(8, 50))
        p = rng.uniform(0.1, 0.3, 8)
        parts = [(u.T @ u, u.T @ v, t) for u, v, t in zip(a, b, p, strict=True)]
        for j in range(8):
            keep = np.arange(8) != j
            expected = fit.prev.base.ridge(
                a[keep].reshape(-1, 8), b[keep].ravel(), p[keep].sum()
            )
            np.testing.assert_allclose(
                fit.solve(parts, j).ravel(), expected, atol=1e-13, rtol=0
            )

    def test_clipping(self):
        for a, b, c in ((0, 0, 0), (-2, 1, 0), (1, 2, 0.5), (2, 1, 1)):
            self.assertEqual(fit.coefficient([[a, b]]), c)
        self.assertEqual(fit.coefficient([[1, 1], [-1, 3]]), 0.0)

    def test_shared_rate(self):
        pred = {k: np.array([0.25, 0.75]) for k in ("internal", "none", *run.prev.MAIN)}
        pred["constant"] = np.array([0.5, 0.5])
        pred["relationOff"] = np.array([0.75, 0.25])
        rates = dict.fromkeys(fit.prev.NAMES, 0.0)
        out = run.adjust(pred, rates)
        np.testing.assert_array_equal(out["relationOff"], pred["constant"])
        rates["internal"] = 0.5
        out = run.adjust(pred, rates)
        np.testing.assert_array_equal(out["relationOff"], [0.625, 0.375])
        np.testing.assert_array_equal(out["internal"], [0.375, 0.625])
        np.testing.assert_array_equal(out["original"], pred["internal"])

    def test_zero_variance(self):
        rows = {
            "a": {"identical": True, "mean": 0.0},
            "b": {"identical": False, "mean": 1.0},
        }
        self.assertIsNone(run.bounds(rows, {"b": np.ones(5)}))
        self.assertEqual(rows["a"]["lower"], 0.0)
        self.assertIsNone(rows["b"]["lower"])
        self.assertIsNotNone(run.bounds(rows, {"b": np.arange(5)}))
        self.assertEqual(rows["a"]["lower"], 0.0)


if __name__ == "__main__":
    unittest.main()
