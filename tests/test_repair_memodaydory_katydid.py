import math
import unittest

import rtm_repair_memodaydory_katydid as k
import torch


class Hidden(unittest.TestCase):
    def test_law(self):
        e = torch.tensor([[1.0, 1.0]], dtype=k.DT)
        h = torch.tensor([0.25], dtype=k.DT)
        self.assertAlmostEqual(float(k.loss(e, h, 0.5)), -math.log(1.125) / 2)

    def test_mirror(self):
        e = torch.tensor([[1.0, -1.0, 0.0, 1.0]], dtype=k.DT)
        h = torch.tensor([0.03, 0.15], dtype=k.DT)
        self.assertAlmostEqual(float(k.loss(-e, h, 0.4)), float(k.loss(e, h, 0.4)))

    def test_defer(self):
        e = torch.zeros(4, 6, dtype=k.DT)
        h = torch.tensor([0.05, 0.4], dtype=k.DT)
        self.assertAlmostEqual(float(k.loss(e, h, 0.8)), 0)

    def test_scan(self):
        model = k.Model(torch.tensor([0.03, 0.27], dtype=k.DT), 0.5, 0.75)
        x = torch.tensor([[0, 2, 3, 1]])
        e = torch.tensor([[1.0, 0.0, -1.0]], dtype=k.DT)
        self.assertEqual(
            k.scan(model, x, e).sign().tolist(), k.direct(model, x, e).sign().tolist()
        )

    def test_late(self):
        model = k.Model(torch.tensor([0.03, 0.27], dtype=k.DT), 0.5, 0.75)
        x = torch.tensor([[1, 1, 1, 1]])
        e = torch.tensor([[1.0, -1.0, 1.0]], dtype=k.DT)
        a = k.scan(model, x, e)
        e[:, -1] *= -1
        b = k.scan(model, x, e)
        torch.testing.assert_close(a[:, :-1], b[:, :-1])
        self.assertNotEqual(a[0, -1], b[0, -1])
