import unittest

import rtm_repair_memodaydory_slatewren as s
import torch


class Positions(unittest.TestCase):
    def test_ambiguous(self):
        x = torch.zeros(16, 9, 8, dtype=s.D)
        x[1::2, -1, 1] = 1.0
        x[:, 0, 2] = 1.0
        x[:, 3, 2] = 2.0
        x[:, -1, 2] = 3.0
        self.assertEqual(s.learn(x, s.oracle(x))[0], [-1, -1])
        x[:, -1, 2] = 0.3
        self.assertEqual(s.learn(x, s.oracle(x))[0], [0, 3])
        self.assertTrue(torch.equal(s.oracle(s.mask(x, [0, 3])), s.oracle(x)))
