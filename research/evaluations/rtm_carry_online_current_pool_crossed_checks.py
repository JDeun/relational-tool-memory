"""Check the two-factor loss decomposition and simultaneous intervals."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_crossed as run


class Crossed(unittest.TestCase):
    def test_only_inference(self):
        x = np.array([[1, 3, 7], [0, 4, 0]] * 2)
        d = run.split(x, np.array([1.0, -1.0, 1e-12]))
        np.testing.assert_array_equal(d["inference"], [1, -1, 7])
        np.testing.assert_array_equal(d["training"], 0)
        np.testing.assert_array_equal(d["increase"], [1, 0, 0])
        np.testing.assert_array_equal(d["decrease"], [0, -1, 0])
        np.testing.assert_array_equal(d["other"], [0, 0, 7])

    def test_exchange(self):
        q = np.random.default_rng(262401).random((4, 25))
        changes = np.arange(-12, 13)
        a = run.split(q, changes)
        b = run.split(q[[0, 2, 1, 3]], changes)
        np.testing.assert_array_equal(a["inference"], b["training"])
        np.testing.assert_array_equal(a["training"], b["inference"])

    def test_bounds(self):
        rows = {k: {"mean": 0.0} for k in "abc"}
        x = np.arange(-10.0, 11.0)
        d = np.stack([x, x[::-1] ** 2 - 37])
        c = run.intervals(rows, [*d, np.zeros_like(x)])
        scale = d.std(axis=1, ddof=1)
        m = np.abs(d / scale[:, None]).max(0)
        self.assertAlmostEqual(c, np.quantile(m, 0.95))
        self.assertIsNone(rows["c"]["bounds"])
        np.testing.assert_allclose(rows["b"]["bounds"], scale[1] * np.array([-c, c]))

    def test_degenerate(self):
        rows = {"x": {"mean": 0.1}}
        self.assertIsNone(run.intervals(rows, [np.full(9, 0.1)]))
        self.assertIsNone(rows["x"]["bounds"])


if __name__ == "__main__":
    unittest.main()
