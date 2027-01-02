import unittest

import rtm_repair_memodaydory_isabelline as i
import torch


class Marker(unittest.TestCase):
    def test_pairs(self):
        axes = torch.eye(8, dtype=i.g.D)[:2]
        v = i.direction(10101993, axes)
        data = i.c.w.a.Inputs(
            torch.zeros(4, 2, 8, dtype=i.g.D), torch.ones(4, 5, dtype=torch.long)
        )
        o = torch.tensor([-1, -1, 1, 1])
        x = i.mark(data, o, v, 10101994, True).x
        torch.testing.assert_close(x[::2], x[1::2])
        torch.testing.assert_close(x @ axes.T, torch.zeros(4, 2, 2, dtype=i.g.D))
        torch.testing.assert_close((x @ v).prod(1), o.double())

    def test_empty_and_orientation(self):
        c = i.c
        frame = c.t.Basis(torch.eye(8, dtype=i.g.D)[:2], torch.eye(8, dtype=i.g.D)[0])
        data = c.w.a.Inputs(
            torch.arange(48, dtype=i.g.D).view(3, 2, 8) / 20,
            torch.ones(3, 5, dtype=torch.long),
        )
        table = (None, torch.full((32, 4, 3), 0.5, dtype=i.g.D))
        receipt = torch.arange(3)

        def read(v):
            return i.posterior(data, frame, table, c.PRIOR, v, receipt)

        plain = c.read(c.decision(data, frame, table, c.PRIOR), receipt)
        v = torch.eye(8, dtype=i.g.D)[4]
        for a, b in zip(plain, read(0 * v), strict=True):
            torch.testing.assert_close(a, b)
        self.assertTrue(c.w.b.restored(read(v), read(-v)))
