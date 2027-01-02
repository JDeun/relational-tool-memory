import unittest

import rtm_repair_memoselect_layer as p
import torch
from test_repair_memocenter_layer import Curve, example


class ChoiceTest(unittest.TestCase):
    def test_sparse(self):
        a = torch.tensor([[2.0, -1, 0], [0.3, 0.3, 0.3], [0.0, 1.0, 1.0]])
        torch.testing.assert_close(
            p.sparse(a), torch.tensor([[1.0, 0, 0], [1 / 3] * 3, [0, 0.5, 0.5]])
        )

    def test_symmetry(self):
        rec, net, _ = example()
        t = Curve()
        a, b = torch.randn(2, 7, 16) * 0.12
        q = torch.randn(7, 2, 16) * 0.12
        choose = p.Select()
        torch.nn.init.normal_(choose.score[-1].weight, std=0.13)
        x, z = p.candidates(t, rec, net, p.triple(a, b, q), "feedback")
        y, v = p.candidates(t, rec, net, p.triple(b, a, q), "feedback")
        w = choose(z, 1)
        r = choose(v, -1)
        torch.testing.assert_close(w, r[:, [0, 2, 1]])
        torch.testing.assert_close(p.blend(x, w), p.blend(y, r))
        torch.testing.assert_close(w, choose(-z, 1))
        torch.testing.assert_close(w.sum(-1), torch.ones(7))
        self.assertTrue((w >= 0).all())

    def test_old(self):
        rec, net, d = example()
        t = Curve()
        for mode in p.MODES:
            x, z = p.candidates(t, rec, net, torch.stack([d, d, d], 1), mode)
            y, _w, k = p.frozen.response(t, rec, net, d, mode)
            torch.testing.assert_close(p.render(t, rec, x[:, 0], mode), y)
            torch.testing.assert_close(k, z[:, 0])

    def test_optimizer(self):
        rec, net, d = example(1536)
        t = Curve()
        for mode in p.MODES:
            with torch.no_grad():
                x, z = p.candidates(t, rec, net, torch.stack([d, -d, d * 0.2], 1), mode)
            mass = torch.rand(3, len(d), 2)
            gate, trace, mean = p.fit(t, rec, x, z, mass / mass.sum(), mode)
            self.assertEqual(trace.shape, (90,))
            torch.testing.assert_close(mean.sum(), torch.tensor(1.0))
            self.assertFalse(gate.training)
            self.assertGreater(gate.score[-1].weight.abs().sum(), 0)
