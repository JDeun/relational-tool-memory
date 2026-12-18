"""R2688. Interval bounds, pooling, removal and restoration."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_isotonic_score as run

fit = run.fit


class Monotone(unittest.TestCase):
    def test_intervals(self):
        np.testing.assert_array_equal(
            fit.bins(np.arange(9) / 8), [0, 1, 2, 3, 4, 5, 6, 7, 7]
        )

    def test_empty_and_truncated(self):
        a = np.array([0.0, -2.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0])
        b = np.array([0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0])
        np.testing.assert_array_equal(
            fit.isotonic(a, b), [0, 0, 0, 0.5, 0.5, 0.5, 1, 1]
        )
        np.testing.assert_array_equal(fit.isotonic(a * 0, b * 0), np.zeros(8))

    def test_weighted_merge(self):
        a = np.array([3.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        b = np.array([3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        np.testing.assert_array_equal(fit.isotonic(a, b), [0.5] * 7 + [1.0])

    def test_partitions(self):
        gen = np.random.default_rng(268801)
        for _ in range(40):
            d = gen.random(8) * (gen.random(8) > 0.15)
            n = gen.normal(0.5, 1.0, 8) * d
            x = fit.isotonic(n, d)
            self.assertTrue((np.diff(x) >= 0).all())
            self.assertAlmostEqual(
                fit.objective(n, d, x), fit.enumerate_min(n, d), places=12
            )

    def test_release_and_reuse(self):
        p = np.array([0.8, 0.1, 0.8, 0.8])
        raw = {k: np.full(4, 0.7) for k in (*fit.prev.NAMES, "trace_mlp")}
        raw.update(
            none=np.zeros(4),
            full=np.array([0.4, 0.4, 0.4, 1.0]),
            local=np.full(4, 0.9),
            relationOff=np.full(4, 0.6),
        )
        rates = {k: np.array([0, 0, 0, 0, 0, 0, 1, 1]) for k in fit.prev.NAMES}
        out, flag, u = run.select(raw, p, rates, 0.1)
        np.testing.assert_array_equal(flag, [1, 1, 1, 0])
        np.testing.assert_array_equal(u, [1, 0, 1, 0])
        np.testing.assert_array_equal(out["internal"], [0.7, 0.4, 0.7, 1.0])
        np.testing.assert_array_equal(out["relationOff"], [0.6, 0.4, 0.6, 1.0])


if __name__ == "__main__":
    unittest.main()
