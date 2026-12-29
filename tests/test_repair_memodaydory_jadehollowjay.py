import unittest

import numpy as np
import rtm_repair_memodaydory_jadehollowjay as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(187956001)
        for k in range(8):
            m.trial(187956001 + 100 * k, k, trained, 32)

    def test_empty(self):
        self.assertTrue(
            (m.policy.optimize(np.zeros(3), np.zeros(3), 0.5, 0.1, 0.003) == 0).all()
        )
