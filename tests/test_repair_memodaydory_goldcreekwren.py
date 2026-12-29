import unittest

import rtm_repair_memodaydory_goldcreekwren as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(188556001)
        for k in range(8):
            m.trial(188556001 + 100 * k, k, trained, 32)

    def test_negative(self):
        both, local, rank = m.transfer(188556808, 0, 128)
        self.assertEqual(rank, [1, 0])
        self.assertLess(both[1], -0.5)
        self.assertAlmostEqual(local[1], 0)
