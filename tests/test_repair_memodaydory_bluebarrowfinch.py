import unittest

import numpy as np
import rtm_repair_memodaydory_bluebarrowfinch as b


class TestPlan(unittest.TestCase):
    def test_literal(self):
        p = (
            np.random.default_rng(158656001)
            .dirichlet(np.ones(16), 128)
            .reshape(-1, 4, 4)
        )
        for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
            v, e = b.objective(p, b.a.TRUTH, x, y)
            self.assertLess(e, 2e-12)
            np.testing.assert_allclose(
                v, b.literal(p, b.a.TRUTH, x, y), atol=2e-13, rtol=0
            )

    def test_channel(self):
        for i in (0, 1):
            np.testing.assert_allclose(b.channel(b.a.TRUTH, i).sum(0), 1)

    def test_moves(self):
        for k in range(6):
            z = b.trial(158656010 + k, k, b.a.TRUTH, 48)
            self.assertLess(z["error"], 2e-12)
            self.assertEqual(z["stats"]["previous"][0], 48)
