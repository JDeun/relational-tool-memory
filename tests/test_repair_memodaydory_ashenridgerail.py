import unittest

import numpy as np
import rtm_repair_memodaydory_ashenridgerail as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(189956001)
        for k in range(8):
            m.trial(189956001 + 100 * k, k, trained, 32)

    def test_complementary(self):
        r = np.array([0.5, 0.5])
        p = np.full((2, 3, 3), 1 / 3)
        v = np.ones_like(p)
        mask = np.ones(2, bool)
        fee = np.array([0.3, 0.3])
        first, policy = m.plan((r, p, v), mask, fee, "pair")
        np.testing.assert_equal(first, [0, 3])
        np.testing.assert_equal(m.follow(first, np.ones(2), mask, fee, policy), [3, 0])
        np.testing.assert_equal(m.plan((r, p, v), mask, fee, "fixed")[0], [0, 0])
