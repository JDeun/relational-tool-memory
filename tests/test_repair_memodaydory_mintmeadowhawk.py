import unittest

import rtm_repair_memodaydory_mintmeadowhawk as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(197956001 + 50)
        for k in range(8):
            m.trial(197956001 + 100 * k, k, trained, 32)

    def test_opposite(self):
        z = 197956071
        self.assertEqual(m.i.identify(z, m.i.sentinel(z, "reversed"))[1], True)

    def test_fixed(self):
        z = 197956071
        self.assertIsNone(m.i.identify(z, m.i.sentinel(z, "constant")))
