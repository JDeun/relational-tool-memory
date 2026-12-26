import unittest

import rtm_repair_memosigned_layer as p
import torch
from test_repair_memocenter_layer import Curve, example


class SignedTest(unittest.TestCase):
    def test_symmetry(self):
        torch.manual_seed(81)
        x = torch.randn(3, 9, 8)
        c = p.centered(x)
        torch.testing.assert_close(c[0], x[0])
        torch.testing.assert_close(c[[0, 2, 1]], p.centered(x[[0, 2, 1]]))
        torch.testing.assert_close((c[1] + c[2]) / 2, x[0])
        self.assertLess(p.discrepancy(c).max(), 1e-5)
        with self.assertRaises(ValueError):
            p.centered(x[1:])

    def test_cap(self):
        x = p.centered(torch.randn(3, 5, 8))
        x[:, 0] = 0
        y, s = p.limit(x)
        self.assertTrue((p.magnitude(y) <= 0.010001).all())
        self.assertLess(p.discrepancy(y).max(), 1.0e-6)
        self.assertEqual(s[0], 1)

    def test_render(self):
        rec, net, _ = example()
        gate = p.prior.Select()
        torch.nn.init.normal_(gate.score[-1].weight, std=0.25)
        a, b = torch.randn(2, 7, 16) * 0.1
        q = torch.randn(7, 2, 16) * 0.1
        t = Curve()

        def call(a, b, q, only=None):
            return p.paths(t, rec, [net] * 4, [gate] * 4, p.prior.triple(a, b, q), only)

        r = call(a, b, q)
        self.assertEqual(r["logits"].shape, (3, 7, 7, 2))
        torch.testing.assert_close(
            r["logits"][:, 0], call(b, a, q)["logits"][[0, 2, 1], 0]
        )
        for i in range(3):
            torch.testing.assert_close(r["logits"][i, 4], r["logits"][0, 0])
            torch.testing.assert_close(r["logits"][0, 0], r["logits"][0, 5])
        self.assertFalse(call(a, b, q[:, :1].expand_as(q))["step"].any())
        self.assertFalse(call(a, b, q, 1)["priorError"].any())
        self.assertTrue((r["midError"] < 1e-5).all())
        direct = p.final_states(t, rec, r["step"])
        torch.testing.assert_close(direct[:, :, :2], r["logits"][:, 0])
