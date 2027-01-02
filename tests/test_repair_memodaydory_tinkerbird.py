import unittest

import rtm_repair_memodaydory_tinkerbird as t
import torch


class Early(unittest.TestCase):
    def test_pack(self):
        data = torch.eye(8, dtype=torch.bool)
        b = t.bitpack(data)
        self.assertEqual(b.tolist(), [1, 2, 4, 8, 16, 32, 64, 128])
        self.assertTrue(t.bitread(b, torch.arange(8)).all())

    def test_safe(self):
        n = t.n
        x = torch.ones((2, 8, 8), dtype=n.D)
        l = n.Facts(
            torch.zeros(2, dtype=torch.long),
            n.REL.expand(2, 3, 8),
            x,
            torch.tensor([[[0, 0]]]),
            torch.ones(8, dtype=n.D) / 8,
            True,
        )
        p = torch.tensor([0.96] + [0.04 / 7] * 7, dtype=n.D).expand(2, 8, 8)
        u = torch.ones(8, dtype=n.D)
        ans, c, _, _ = t.select(l, (u, u * 0), p)
        self.assertTrue(ans.all())
        self.assertEqual(c.tolist(), [1, 1])
        ans, c, near, _ = t.select(l, (u * 0, u * 0), p)
        self.assertFalse(ans.any())
        self.assertEqual(near, 16)
