import unittest

import numpy as np
import rtm_repair_memodaydory_snowridgechat as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(200756001 + 50)
        for k in range(8):
            m.trial(200756001 + 100 * k, k, trained, 32)

    def test_detect(self):
        import itertools

        x = np.tile(np.array(list(itertools.product([False, True], repeat=6))), (6, 1))
        rank = np.repeat(np.arange(6) * 4, 64)
        for cut in m.CUTS:
            y = 1.0 - 2.0 * (x[:, 3] ^ (rank < cut) ^ True)
            self.assertEqual(m.fit(x, rank, y), (cut, 3, True))
        self.assertIsNone(m.fit(x, rank, np.zeros(len(rank))))

    def test_partition(self):
        R, _, _, _, _ = m.setup(200756071, 4)
        self.assertEqual(np.sum(m.ranks(R) < 8), 8)
