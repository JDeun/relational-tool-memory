import unittest

import rtm_repair_memodaydory_firharborlark as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(189356001)
        for k in range(8):
            m.trial(189356001 + 100 * k, k, trained, 32)

    def test_budget(self):
        *_, second = m.samples(189356811, 1)
        for count in [0, 384, 768]:
            y, mask = second(count)
            self.assertEqual(mask.sum(), count)
            self.assertTrue((abs(y) == 1).all())
