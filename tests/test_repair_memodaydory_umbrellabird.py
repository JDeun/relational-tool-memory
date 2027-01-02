import unittest

import rtm_repair_memodaydory_umbrellabird as b
import torch


class Geometry(unittest.TestCase):
    def test_blind(self):
        h = torch.ones((1, 1), dtype=torch.int64)
        for _ in range(4):
            h = torch.kron(torch.tensor([[1, 1], [1, -1]]), h)
        a = h[:, :5]
        x = torch.stack([a[:, 3], -a[:, 3]])[:, None].expand(-1, 2, -1)
        u = torch.ones(2, dtype=torch.int64)
        p = b.pack(x, a[:, :3])
        self.assertEqual(p.shape, (2, 7))
        self.assertTrue(torch.equal(p[0], p[1]))
        q = b.read(x, a, b.CASES["large"], p, u, u)
        self.assertEqual(q[0].tolist(), [True, False])
        self.assertTrue(q[1].all())
        self.assertTrue(
            torch.equal(
                b.fp64(x, a, b.CASES["large"], u, u) * 512,
                b.vote(b.raw(x, a, b.CASES["large"]), u, u).double(),
            )
        )

    def test_over(self):
        x = torch.full((1, 2, 16), 99)
        self.assertTrue(b.pack(x, torch.ones((16, 4), dtype=torch.int64))[0, -1] >= 128)

    def test_tie(self):
        self.assertEqual(
            b.vote(torch.zeros((1, 2, 3)), torch.ones(1), torch.ones(1)).item(), 0
        )
