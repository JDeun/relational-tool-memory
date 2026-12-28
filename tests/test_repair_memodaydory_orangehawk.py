import unittest

import numpy as np
import rtm_repair_memodaydory_orangehawk as r


class Joint(unittest.TestCase):
    def test_moments(self):
        rng = np.random.default_rng(645)
        for i in range(4):
            a, t = r.fixture(rng, i, 28)
            best = r.assess(t, t)
            for law in a.values():
                m, z = law
                self.assertAlmostEqual(m.sum(), 1.0)
                np.testing.assert_allclose(
                    z.sum(2), np.repeat(m[:, None, :], 4, axis=1)
                )
                self.assertTrue((r.assess(law, t)[:2] <= best[:2] + 1e-12).all())

    def test_noiseless(self):
        x = r.tables([(1.0, np.full(16, 1 / 16), np.zeros(4))])
        np.testing.assert_allclose(r.assess(x, x), [1, 1, 0, 1, 1, 1, 1])
