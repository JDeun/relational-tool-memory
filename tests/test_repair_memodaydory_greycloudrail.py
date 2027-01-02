import unittest

import rtm_repair_memodaydory_greycloudrail as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(193956001)
        for k in range(8):
            m.trial(193956001 + 100 * k, k, trained, 32)

    def test_range(self):
        _, u = m.train(193956001, 1)
        self.assertTrue(0.0 <= u <= 1.0)
