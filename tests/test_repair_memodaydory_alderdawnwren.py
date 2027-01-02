import unittest

import rtm_repair_memodaydory_alderdawnwren as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(190556001)
        for k in range(8):
            m.trial(190556001 + 100 * k, k, trained, 32)

    def test_active(self):
        x = m.trial(190556807, 3, m.a.c.fit(190556808), 64)
        self.assertTrue(x["info"]["bank"][0] % 2 == 0)
