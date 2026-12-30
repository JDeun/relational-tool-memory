import unittest

import numpy as np
import rtm_repair_memodaydory_mistpinejay as a


class TestMoments(unittest.TestCase):
    def test_quadratic(self):
        rng = np.random.default_rng(240956001)
        for p in (
            np.array([0, 0, 1.0, 0, 0]),
            np.ones(5) / 5,
            rng.dirichlet(np.ones(5)),
        ):
            hi, lo = rng.random((2, 2, 8))

            def outer(r, hi=hi, lo=lo):
                x, y = hi * (1 + r) / 2 + lo * (1 - r) / 2
                return np.outer(x, y)

            u, v = a.nodes(np.array([p @ a.GRID]), np.array([p @ (a.GRID**2)]))
            b = 2 * u[0] - 1
            np.testing.assert_allclose(
                sum(w * outer(t) for t, w in zip(a.GRID, p, strict=True)),
                (1 + v[0]) / 2 * outer(b) + (1 - v[0]) / 2 * outer(-b),
                atol=1e-14,
                rtol=0,
            )

    def test_exclusion(self):
        hi = np.linspace(0.1, 0.9, 8)
        lo = 1 - hi
        use = np.arange(8) < 6
        original = a.leave_pair(hi, lo, use, check=True)
        for i in range(0, 8, 2):
            alt = hi.copy()
            alt[i : i + 2] = 0.08
            alt[6:] = 0.12
            other = a.leave_pair(alt, lo, use, check=True)
            for v, z in zip(original, other, strict=True):
                np.testing.assert_array_equal(v[i : i + 2], z[i : i + 2])

    def test_integration(self):
        seed = 240956001
        params = a.unpack(a.train(seed)["params"])
        for k in (0, 1, 7):
            result = a.trial(seed + 100 * k, k, 256, params)
            self.assertEqual(result["paths"]["memory"], result["paths"]["direct"])
