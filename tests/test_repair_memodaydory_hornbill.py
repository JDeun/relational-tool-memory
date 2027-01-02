import unittest

import rtm_repair_memodaydory_hornbill as h
import torch


class Column(unittest.TestCase):
    def test_overwrite(self):
        x = torch.zeros(2, 4, 3, 2)
        y = h.patch(x, torch.tensor([1.0, -1.0]))
        self.assertEqual(y[:, 0, :, 0].tolist(), [[1, 1, 0], [1, -1, 0]])
        self.assertEqual(int(x.count_nonzero()), 0)

    def test_negative_gate(self):
        t = h.t.make(358111)
        d = h.draw(358112, 1, 4, 24, 2)
        f = h.capture(t, d.words).rows[0]
        z = torch.tensor([[1.0, 2.0], [0.0, 1.0], [-1.0, 2.0], [2.0, -1.0]], dtype=h.DT)
        m = torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=h.DT)
        out = h.physical(t.nets[1], f.state, f.origin, -f.gate.abs(), z, m)
        self.assertEqual(out.sign().tolist(), [-1, 1, -1, 1])

    def test_zero_gate(self):
        with self.assertRaises(ArithmeticError):
            h.physical(None, None, None, torch.zeros(1, 8), None, None)

    def test_code(self):
        words = torch.tensor([[16, 4, 14, 12, 13]])
        self.assertEqual(h.trusted(1, words).tolist(), [[-1, -1, 1]])

    def test_neutral(self):
        self.assertEqual(
            h.reduced(torch.tensor([[1.0, 3.0]]), torch.zeros(1)).item(), 1.0
        )
