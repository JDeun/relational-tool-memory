import unittest

import rtm_repair_memodaydory_spinifex as t
import torch


class Bounds(unittest.TestCase):
    def test_stationary(self):
        a = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64)
        b = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)
        y = t.minimum(a, b, torch.tensor(2.0, dtype=torch.float64).log())
        self.assertTrue(
            torch.allclose(y, torch.tensor([2.0, -2.5, -1.5], dtype=torch.float64))
        )

    def test_flag(self):
        x = torch.tensor([[[0.0, 4.0, -4.0], [8.0, -8.0, 12.0]]], dtype=torch.float64)
        for bits in t.STEPS:
            y, over = t.unpack(t.pack(torch.cat((x, x * 100)), bits), bits)
            self.assertEqual(over.tolist(), [False, True])
            self.assertTrue(torch.equal(y[0], x[0]))

    def test_decision(self):
        u, v, w = torch.eye(3, dtype=torch.float64)
        model = t.w.Model(
            torch.eye(3, dtype=torch.float64),
            torch.eye(3, dtype=torch.float64),
            t.w.BASE,
        )
        x = torch.stack((u - v, w + u))[None]
        data = t.m.Input(
            x,
            torch.ones(1, dtype=torch.float64),
            torch.ones(1, 3, dtype=torch.float64),
            torch.ones(1, 2, dtype=torch.float64),
        )
        for bits in t.STEPS:
            out = t.compute(t.pack(x, bits), bits, data, model)
            self.assertTrue(torch.equal(out[0], t.f.read(data, model)[-1]))
