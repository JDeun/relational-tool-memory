"""R2435. Compare the analytic resampling formula to an exact weighted sum."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_allocation as study


class Allocation(unittest.TestCase):
    def test_weighted(self):
        rng = np.random.default_rng(2435)
        base, full, y = rng.random((3, 5, 9, 6))
        stop = rng.integers(0, 4, (5, 9))
        error = rng.integers(0, 2, (5, 9))
        a = rng.random((5, 9))
        real, avg, random, cost = study.losses(base, full, y, a, stop, error)
        w = np.broadcast_to(study.old.W, stop.shape)
        for i, j in np.ndindex(a.shape):
            use = (stop == stop[i, j]) & (error == error[i, j])
            p = w[use] / w[use].sum()
            pred = base[i, j] + a[use, None] * (full[i, j] - base[i, j])
            expected = p @ ((pred - y[i, j]) ** 2)
            np.testing.assert_allclose(random[i, j], expected, rtol=0, atol=1e-14)
            np.testing.assert_allclose(
                avg[i, j], (p @ pred - y[i, j]) ** 2, rtol=0, atol=1e-14
            )
        np.testing.assert_allclose(real, (base + a[..., None] * (full - base) - y) ** 2)
        np.testing.assert_allclose(random, avg + cost)

    def test_constant(self):
        s = np.zeros((4, 9), int)
        e = s.copy()
        e[:, 0] = 1
        a = np.where(e, 0.75, 0.25)
        m, v = study.moments(a, s, e)
        np.testing.assert_array_equal(a, m)
        np.testing.assert_array_equal(v, np.zeros_like(v))


if __name__ == "__main__":
    unittest.main()
