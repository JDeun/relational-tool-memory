import unittest

import rtm_repair_memodaydory_yellowbill as y
import torch


class Offsets(unittest.TestCase):
    def test_full(self):
        x = torch.zeros(64, dtype=torch.long)
        a = torch.cartesian_prod(y.n.REL, y.n.REL)
        p, s, b = y.corrected(x, a, a)
        self.assertEqual(p, 1.0)
        self.assertFalse(b)
        self.assertEqual(s, [1.0, 1.0, 1.0])

    def test_dead(self):
        x = torch.zeros(64, dtype=torch.long)
        a = torch.cartesian_prod(y.n.REL, y.n.REL)
        self.assertTrue(y.corrected(x, a, a * 0)[2])
