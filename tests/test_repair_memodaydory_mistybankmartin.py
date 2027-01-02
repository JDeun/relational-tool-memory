import unittest

import numpy as np
import rtm_repair_memodaydory_mistybankmartin as a


class TestPair(unittest.TestCase):
    def test_exact(self):
        self.assertGreater(a.F(a.rational()[-1]), 0)

    def test_cases(self):
        for k in range(4):
            v = a.trial(158456001 + k, k, 96)
            if k >= 2:
                self.assertEqual(v["stats"][3], 0)

    def test_table(self):
        rng = np.random.default_rng(158456101)
        t = a.q.World(rng, 128, 0)
        p = rng.dirichlet(np.ones(16), 128).reshape(-1, 4, 4)
        ans = a.decide(p, t.x)[0]
        mass = a.literal(p, t.x)
        np.testing.assert_allclose(
            mass[np.arange(128), ans[::2], ans[1::2]], mass.max((1, 2)), atol=1e-13
        )

    def test_rate(self):
        self.assertAlmostEqual(a.C / a.B, 150 / 227)
