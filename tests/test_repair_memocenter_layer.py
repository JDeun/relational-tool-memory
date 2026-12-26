import unittest

import rtm_repair_memocenter_layer as p
import torch
from test_repair_memobind_run import FakeTail


class Curve(FakeTail):
    def __init__(self):
        self.calls = []

    def replay(self, h, skip, aux):
        y = h + skip + 0.2 * h.square()
        if y.requires_grad:
            y.retain_grad()
        self.calls.append(y)
        return y


def example(n=7):
    torch.set_num_threads(1)
    torch.manual_seed(353)
    h = torch.randn(n, 8)
    rec = {"h": h, "skip": h, "aux": h}
    rec["replayed"] = Curve().replay(h, h, h)
    return rec, p.Write(8, 16, 10), torch.randn(n, 2, 16) * 0.01


class GateTest(unittest.TestCase):
    def test_path_and_gradient(self):
        rec, net, x = example()
        torch.nn.init.normal_(net.gate.weight, std=0.05)
        tail = Curve()
        y, w, _ = p.response(tail, rec, net, x, "feedback")
        self.assertEqual(len(tail.calls), 2)
        y.sum().backward()
        self.assertGreater(tail.calls[0].grad.abs().sum(), 0)
        self.assertGreater(net.gate.weight.grad.abs().sum(), 0)
        self.assertTrue(((w >= 0) & (w <= 2)).all())
        y2, v, _ = p.response(tail, rec, net, x, "vector")
        self.assertEqual(len(tail.calls), 3)
        self.assertFalse(torch.equal(w, v))
        self.assertFalse(torch.equal(y2, y))

    def test_quiet(self):
        rec, net, x = example()
        tail = Curve()
        y, w, _ = p.response(tail, rec, net, x, "feedback")
        baseline = p.original.parallel.response(tail, rec, net, x, "internal")[0]
        torch.testing.assert_close(y, baseline)
        self.assertTrue((w == 1).all())
        torch.nn.init.normal_(net.gate.weight, std=0.1)
        self.assertTrue(torch.equal(y, p.response(tail, rec, net, x, "disabled")[0]))
        for mode in p.MODES:
            v, w, z = p.response(tail, rec, net, 0 * x, mode)
            self.assertTrue((z == 0).all() and (w == 1).all())
            self.assertTrue(
                torch.equal(
                    v,
                    torch.zeros_like(v)
                    if mode == "direct"
                    else tail.project(rec["replayed"]),
                )
            )

    def test_fit(self):
        rec, _, x = example(768)
        sizes = []
        for mode in p.MODES:
            reader, curve = p.fit(Curve(), rec, x, torch.arange(768) % 2, mode, 10)
            self.assertEqual(curve.shape, (80,))
            self.assertTrue(reader.gate.weight.abs().sum() > 0)
            self.assertFalse(any(a.requires_grad for a in reader.parameters()))
            sizes.append(sum(a.numel() for a in reader.parameters()))
        self.assertEqual(len(set(sizes)), 1)

    def test_center(self):
        rec, net, x = example()
        torch.nn.init.normal_(net.gate.weight)
        episode, relation, _ = net.components(rec["h"], x)
        _step, s = net.combine(episode, relation, torch.ones_like(episode))
        self.assertTrue((s == 1).all())
        fixed = p.fixed(Curve(), rec, net, x, torch.ones(2))
        torch.testing.assert_close(
            fixed, p.response(Curve(), rec, net, x, "disabled")[0]
        )

    def test_priority(self):
        a, b = torch.randn(2, 8, 12)
        q = torch.randn(8, 2, 12)
        left = p.weighted(a, b, q, 0)
        right = p.weighted(a, b, q, 1)
        self.assertFalse(torch.equal(left, right))
        self.assertTrue(torch.equal(left, p.weighted(b, a, q, 1)))
        self.assertTrue(torch.equal(-left, p.weighted(a, b, q.flip(1), 0)))
        self.assertFalse(p.weighted(a, b, q[:, :1].expand_as(q), 1).any())
