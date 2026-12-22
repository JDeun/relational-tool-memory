import unittest

import rtm_repair_memoprobe_layer as m
import torch
from test_repair_memocenter_layer import Curve, example


class TestDisagreement(unittest.TestCase):
    def test_silent_and_directions(self):
        a = torch.tensor([[1.0, 0.0]] * 5)
        b = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 0.0], [-1.0e-12, 0.0]]
        )
        w = m.weight(a, b)
        torch.testing.assert_close(w, torch.tensor([0.0, 0.5, 1.0, 0.0, 0.0]))
        torch.testing.assert_close(w, m.weight(b, a))

    @torch.no_grad()
    def test_actual_reaction(self):
        rec, net, _ = example()
        gate = m.prior.Select()
        torch.nn.init.normal_(net.gate.weight, std=0.15)
        a, b = torch.randn(2, 7, 16) * 0.1
        q = torch.randn(7, 2, 16) * 0.1
        tail = Curve()
        out, w, s = m.paths(tail, rec, [net] * 4, [gate] * 4, m.prior.triple(a, b, q))
        self.assertEqual(tuple(out.shape), (5, 5, 7, 2))
        self.assertTrue((w[0] != w[1]).any())
        torch.testing.assert_close(out[0, [0, 3, 4]], out[1, [0, 3, 4]])
        torch.testing.assert_close(w[1], m.weight(*s[3:]))
        for j in (1, 2):
            torch.testing.assert_close(
                s[j], s[0] * (1 - w[0, :, None]) + s[j + 2] * w[0, :, None]
            )
        for i, x in enumerate(s):
            torch.testing.assert_close(
                out[0, i], m.prior.render(tail, rec, x, "feedback")
            )
