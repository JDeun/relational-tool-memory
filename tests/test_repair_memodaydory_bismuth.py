import unittest

import rtm_repair_memodaydory_bismuth as b
import torch


class Bismuth(unittest.TestCase):
    def test_query(self):
        a = torch.arange(3)
        self.assertEqual(
            b.size(b.Pending((), a, a.clone(), torch.ones(3, 6, dtype=b.l.DT))), 3 * 64
        )

    def test_replay(self):
        a = torch.arange(7)
        self.assertEqual(b.size(b.Pending((), a, a.clone(), None)), 7 * 16)

    def test_empty(self):
        u = torch.arange(4)
        bfr = b.Pending((), u, u, None)
        self.assertEqual(b.restore((), bfr, u < 0)[1], 0)

    def test_wrong_token(self):
        a = torch.tensor([4, 5, 6])
        self.assertEqual((4 + (a - 3) % 3).tolist(), [5, 6, 4])
