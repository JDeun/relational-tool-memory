import unittest

import rtm_repair_memodaydory_riverpinehawk as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(188356001)
        for k in range(8):
            m.trial(188356001 + 100 * k, k, trained, 32)

    def test_transfer(self):
        both, local, rank = m.transfer(188356809, 0, 128)
        self.assertEqual(rank, [1, 0])
        self.assertAlmostEqual(local[1], 0)
        self.assertGreater(both[1], 0.5)
