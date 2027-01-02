import unittest

import rtm_repair_memodaydory_granitebaywren as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(187556001)
        for k in range(8):
            m.trial(187556001 + 100 * k, k, trained, 32)

    def test_request(self):
        for p in (0, 1):
            self.assertTrue((m.demand(187556901, 20, p) == p).all())
