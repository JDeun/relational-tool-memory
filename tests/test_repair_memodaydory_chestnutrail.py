import unittest

import rtm_repair_memodaydory_chestnutrail as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(187756001)
        for k in range(8):
            m.trial(187756001 + 100 * k, k, trained, 32)

    def test_choices(self):
        for z, num in [
            ((0.05, 0.01, 0.1, 0, 0.1), 0),
            ((0.4, 0.4, 0.1, 0, 0.3), 1),
            ((0.4, 0.1, 1, 0.5, 0.02), 2),
        ]:
            self.assertEqual(m.optimize(*z), num)
