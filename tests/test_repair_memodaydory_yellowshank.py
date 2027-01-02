import unittest

import rtm_repair_memodaydory_yellowshank as y
import torch


class Query(unittest.TestCase):
    def test_reversal(self):
        x = {"e": torch.tensor([0, 0]), "h": torch.tensor([1, 0])}
        self.assertEqual(
            y.posterior(x, torch.zeros(1, 2, dtype=y.D)).tolist(),
            [0.25, 0.25, 0.75, 0.75],
        )

    def test_contraction(self):
        _, _, net, w = y.r.init(38909998)
        u = torch.arange(24, dtype=y.D).view(3, 8)
        torch.testing.assert_close(y.inner(net, w, u), y.contracted(net, w, u))

    def test_gate(self):
        z = torch.tensor([[[3.0], [6.0]], [[2.0], [5.0]]], dtype=y.D)
        p = torch.tensor([0.75, 0.25], dtype=y.D)
        self.assertEqual(
            y.inside({"states": z}, p, None, True).ravel().tolist(), [6.0, 2.0]
        )
