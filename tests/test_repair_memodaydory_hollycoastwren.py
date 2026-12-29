import unittest

import rtm_repair_memodaydory_hollycoastwren as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(188956001)
        for k in range(8):
            m.trial(188956001 + 100 * k, k, trained, 32)

    def test_grid(self):
        self.assertEqual(len({m.plan(k) for k in range(8)}), 8)
