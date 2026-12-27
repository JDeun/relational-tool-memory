import unittest

import rtm_repair_memodaydory_albatross as a
import torch


class Lookup(unittest.TestCase):
    def test_target(self):
        x = torch.zeros((1, 9, 8), dtype=a.D)
        x[0, 8, 7] = 3
        x[0, 7, 1] = -3
        x[0, 7, 6] = 3
        x[0, 1, 0] = 1
        x[0, 2, 0] = 2
        k, p, s, v = a.decode(x, torch.eye(8, dtype=a.D)[0])
        self.assertEqual(
            (int(k[0]), p[0].tolist(), s[0].tolist()), (3, [1, 2], [-1, 1])
        )
        self.assertLess(float(a.mix(v, torch.ones(1))[0]), 0)
        self.assertGreater(float(a.mix(v, -torch.ones(1))[0]), 0)
