import unittest

import rtm_repair_memodaydory_tahr as t
import torch


class PairedWrites(unittest.TestCase):
    def test_projection(self):
        predicted, coeffs = t.signs(torch.eye(4, dtype=t.l.DT))
        self.assertEqual(predicted.tolist(), [list(row) for row in t.PAIRS])
        self.assertEqual(len(coeffs), 2)

    def test_hidden_mean(self):
        values = torch.tensor([[[1, -1]] * 4], dtype=t.l.DT)
        saved = t.direct(values)
        self.assertEqual(saved.tolist(), [[[0.125, -0.125], [0, 0], [0, 0]]])
        self.assertTrue(torch.equal(t.decode(saved), values))

    def test_update_and_hold(self):
        x = torch.tensor([[[-1, 1], [1, 1], [-1, -1], [1, 1]]], dtype=t.l.DT)
        state = torch.zeros((1, 2, 3, 2), dtype=t.l.DT)
        for i in range(5):
            decay = torch.full((1, 2), -0.2, dtype=t.l.DT)
            beta = torch.ones((1, 6), dtype=t.l.DT)
            key = torch.zeros((1, 3, 2, 3), dtype=t.l.DT)
            value = torch.ones((1, 3, 2, 2), dtype=t.l.DT)
            gates = t.reserve(i, x, decay, beta, key, value)
            self.assertTrue(
                torch.equal(gates[:, 1::2], torch.ones_like(gates[:, 1::2]))
            )
            self.assertEqual(float(decay[0, 1]), -0.2)
            state = t.l.g.s.advance(state, decay, gates, key, value)
            if i >= 3:
                torch.testing.assert_close(state[:, 0], t.direct(x), atol=1e-13, rtol=0)
                torch.testing.assert_close(t.decode(state[:, 0]), x, atol=1e-13, rtol=0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            t.process(None, torch.zeros((1, 8), dtype=torch.long))
