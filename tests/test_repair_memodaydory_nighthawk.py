import unittest

import rtm_repair_memodaydory_nighthawk as n
import torch


class Addresses(unittest.TestCase):
    def test_repeated(self):
        history = torch.tensor([[[0, 3], [0, 3], [0, 3]]])
        f = (torch.arange(8) == 0).double() * 8 + 1
        p = n.belief(history, f, True)
        self.assertEqual(float(p[0, 3]), 9 / 16)
        self.assertTrue(n.belief(history, f, False)[0, 3] > p[0, 3])

    def test_paths(self):
        r = n.REL
        t = torch.stack((r ^ 1, r.flip(0), r))[None]
        keys = n.trace(torch.tensor([3]), t)
        self.assertEqual(int(keys[-1][0, 4]), 1)
        z = torch.ones((1, 8, 8), dtype=n.D)
        data = n.Facts(
            torch.tensor([3, 3]),
            t.repeat(2, 1, 1),
            z.repeat(2, 1, 1),
            torch.tensor([[[1, 0], [2, 3], [4, 5]]]),
            torch.ones(8, dtype=n.D),
            False,
        )
        u, v = torch.eye(8, dtype=n.D)[:2]
        x = n.memory(data, data.history, (u, v))
        self.assertTrue(torch.allclose(x[-2], n.direct(data, x[0], (u, v))))

    def test_undo(self):
        t = torch.tensor([[[1, 2], [0, 4], [3, 1]]])
        self.assertTrue(torch.equal(t, n.rewrite(n.rewrite(t))))
