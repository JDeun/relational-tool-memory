import unittest

import numpy as np
import rtm_repair_memodaydory_tideozel as r


class Distance(unittest.TestCase):
    def test_separation(self):
        q = np.full((3, 6, 4), 0.25)
        self.assertEqual(r.separate(q), 0)
        q[0, 2] = [1.0, 0.0, 0.0, 0.0]
        self.assertEqual(r.separate(q), 0)
        q[1, 2] = [0.0, 0.0, 1.0, 0.0]
        self.assertEqual(r.separate(q), 2)

    def test_permute(self):
        q = r.h.pairs(
            r.p.h.maps(r.p.train(np.random.default_rng(87399001))).reshape(3, 12)
        )
        self.assertEqual(
            r.separate(q), r.separate(q[[1, 0, 2], :, :][:, :, [2, 1, 0, 3]])
        )
