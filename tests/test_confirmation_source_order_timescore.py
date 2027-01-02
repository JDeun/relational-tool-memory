import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_timescore as m


class TestTimeScore(unittest.TestCase):
    def test_paired(self):
        a = np.random.default_rng(22).random((3, 4, 2, 3, len(m.ARMS)))
        d, ci = m.bootstrap(a, 100)
        rng = np.random.Generator(np.random.PCG64(m.BOOT))
        idx = rng.integers(4, size=(100, 3, 4))
        boot = a[np.arange(3)[None, :, None], idx]
        gaps = (boot[..., 1:] - boot[..., :1]).mean((1, 2))
        np.testing.assert_allclose(
            ci,
            np.moveaxis(np.quantile(gaps, [0.025, 0.975], axis=0), 0, -1),
            atol=1e-14,
            rtol=0,
        )
        np.testing.assert_allclose(d, (a[..., 1:] - a[..., :1]).mean((0, 1)))

    def test_gates(self):
        d = np.full((2, 3, len(m.ARMS) - 1), 0.001)
        ci = np.stack((d * 0.8, d * 1.2), -1)
        self.assertTrue(m.gates(d, ci).all())
        d[0, 0, m.ARMS.index("count") - 1] = 0.0009
        ci[0, 1, m.ARMS.index("main") - 1, 0] = 0
        d[1, 2, m.ARMS.index("direct") - 1] = 0
        g = m.gates(d, ci)
        np.testing.assert_array_equal(g[0, 0], [1, 0, 0])
        np.testing.assert_array_equal(g[0, 1], [0, 1, 1])
        np.testing.assert_array_equal(g[1, 2], [1, 1, 0])

    def test_bad_stratum(self):
        with self.assertRaises(ValueError):
            m.bootstrap(np.ones((2, 8, 2, 3, len(m.ARMS))))
