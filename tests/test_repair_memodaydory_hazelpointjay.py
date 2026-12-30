import unittest

import numpy as np
import rtm_repair_memodaydory_hazelpointjay as a


class Scaling(unittest.TestCase):
    def test_partition(self):
        first = np.where(np.arange(2048) // 2 % 2 == 0, 1, 3)
        reply = (first == 1).astype(float)
        limited, y = a.limited(first, reply)
        self.assertEqual((limited == 1).sum(), 256)
        self.assertEqual(y.sum(), 256)
        other = reply.copy()
        other[512:] *= -1
        np.testing.assert_array_equal(a.limited(first, other)[1], y)

    def test_equivalence(self):
        seed = 242956001
        model = a.b.unpack(a.b.train(seed)["params"])
        for k, n in ((0, 256), (1, 256), (7, 1024)):
            r = a.trial(seed + 100 * k, k, n, model)
            self.assertEqual(r["paths"]["memory"], r["paths"]["direct"])
            self.assertEqual(r["cuts"]["memory"][1][0][0], n // 8)
            self.assertEqual(r["cuts"]["short"][1][1][0], n * 3 // 8)
