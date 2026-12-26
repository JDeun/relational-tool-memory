import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_zebu as z
import torch


class Repair(unittest.TestCase):
    def item(self):
        return SimpleNamespace(
            k=torch.tensor([[[[1.0, 0.0]], [[0.5, 0.5]]]], dtype=torch.double),
            b=torch.tensor([[1.0, 0.5]], dtype=torch.double),
            d=torch.log(torch.tensor([[0.5]], dtype=torch.double)),
        )

    def test_gates(self):
        delta = torch.tensor([[[[1.0, 2.0], [4.0, 8.0]]]], dtype=torch.double)
        out = z.transport(delta, self.item())
        self.assertTrue(
            torch.equal(
                out, torch.tensor([[[[-0.25, -0.5], [1.75, 3.5]]]], dtype=torch.double)
            )
        )
        self.assertTrue(
            bool((out.norm(dim=(-1, -2)) <= z.envelope(delta, [self.item()])).all())
        )

    def test_order(self):
        q = torch.tensor([[[1.0, 2.0]]], dtype=torch.double)
        self.assertTrue(
            torch.equal(
                z.adjoint(q, [self.item()]),
                torch.tensor([[[0.0, 0.8125]]], dtype=torch.double),
            )
        )
        self.assertTrue(torch.equal(z.adjoint(q, []), q))

    def test_bad(self):
        f = self.item()
        f.b[0, 0] = 1.1
        with self.assertRaises(ArithmeticError):
            z.innovations(f)
