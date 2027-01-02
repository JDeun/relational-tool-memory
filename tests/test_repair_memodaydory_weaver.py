import unittest

import rtm_repair_memodaydory_weaver as w
import torch


class Temporal(unittest.TestCase):
    def test_analytic(self):
        j = torch.tensor([[[0], [0]]])
        s = torch.tensor([[[1.0], [-1.0]]], dtype=w.DT)
        p = torch.tensor([0.75, 0.25], dtype=w.DT)
        self.assertEqual(float(w.bayes(j, s, p, 0)), 0.0)
        self.assertEqual(float(w.bayes(j, s, p, 0.5)), -0.5)

    def test_opposite(self):
        j = torch.tensor([[[1]]])
        s = torch.ones((1, 1, 1), dtype=w.DT)
        p = torch.tensor([0.8, 0.25], dtype=w.DT)
        self.assertEqual(float(w.bayes(j, s, p, 0.3)), -0.5)

    def test_order(self):
        par = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, -1.0]], dtype=w.DT)
        j = torch.tensor([[[0], [1]]])
        s = torch.ones_like(j, dtype=w.DT)
        self.assertEqual(float(w.direct(par, "sum", j, s)), 0.0)
        self.assertEqual(float(w.direct(par, "fixed", j, s)), -0.5)
        self.assertEqual(float(w.direct(par, "content", j.flip(1), s)), 0.5)

    def test_partition(self):
        x = torch.tensor([[22] + [1, 6, 11] * 8 + [4, 5, 6]])
        j, s = w.unpack(x)
        self.assertEqual(j[0, 7].tolist(), [0, 1, 1])
        self.assertEqual(s[0, 0].tolist(), [1, -1, 1])
        self.assertEqual(
            w.features(j, s)[:, 0:2].tolist(), [[1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]
        )

    def test_hits(self):
        target = torch.tensor([[-1, -1, 1]])
        row = w.Data(None, target, torch.tensor([[True, False, True]]))
        r = w.accuracy(torch.tensor([[-1, 1, 0]]), row)
        self.assertEqual([r["changed_hits"], r["stable_hits"], r["joint"]], [2, 0, 0])
