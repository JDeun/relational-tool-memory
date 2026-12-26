"""DAVIT hand fixtures. No generated weights, inputs, or formal seeds."""

import unittest

import rtm_repair_memodaydory_davit as davit
import torch


class _Toy:
    def __init__(self):
        self.w = {
            "model.embed_tokens.weight": torch.tensor(
                [[0] * 8, [1, -1] * 4, [-1, 1] * 4], dtype=torch.float64
            )
        }

    def layer(self, x, j):
        return x.cumsum(dim=1) if j == 4 else x


class Davit(unittest.TestCase):
    def test_local_rule_and_transfer(self):
        net = _Toy()
        ids = torch.tensor([[1, 0], [2, 0]])
        h = net.w["model.embed_tokens.weight"][ids]
        trace = davit.read(net, h, 1)
        self.assertTrue(torch.equal(trace.layer3[:, -1], h[:, -1]))
        self.assertAlmostEqual(
            trace.written[0, 0, 0].item(),
            1 + 0.5 * torch.tanh(torch.tensor(8**0.5, dtype=torch.float64)).item(),
        )
        summary = davit.audit(net, ids)
        self.assertEqual(summary["last"]["opposite"], 6)
        self.assertEqual(summary["mean"]["quadraticErrors"], 0)
        self.assertEqual(summary["lastStateChanges"], 12)
        self.assertEqual(max(summary["controlsMaxAbsError"].values()), 0)

    def test_cubic(self):
        m = torch.arange(-3, 4, dtype=torch.float64)[:, None] / 3
        exact = davit.metrics(2 + 3 * m + m * m)
        self.assertEqual(exact["quadraticErrors"], 0)
        cubic = davit.metrics(m**3 - m / 2)
        self.assertEqual(cubic["quadraticErrors"], 4)
        self.assertEqual(cubic["effectSignMismatches"], 4)

    def test_zero_and_nonfinite(self):
        x = torch.zeros(7, 1, dtype=torch.float64)
        self.assertEqual(davit.metrics(x)["opposite"], 0)
        x[2] = torch.inf
        with self.assertRaises(ArithmeticError):
            davit.metrics(x)
