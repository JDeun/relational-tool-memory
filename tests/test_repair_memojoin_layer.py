import unittest

import rtm_repair_memojoin_layer as p
import torch
from test_repair_memobind_run import FakeTail
from test_repair_memocenter_layer import Curve, example


class TestJoin(unittest.TestCase):
    def setUp(self):
        self.rec, _, _ = example()
        self.net = p.Join(8, 10, 6)
        self.x = torch.randn(7, 2, 10)
        self.vec = torch.ones(7)

    def test_independent(self):
        a, b, e = self.net(self.rec["h"], self.x, self.vec)
        other = self.x.clone()
        other[:, 1] *= -1
        c, d, f = self.net(self.rec["h"], other, -self.vec)
        for u, v in ((a, c), (b, d), (e[:, 0], f[:, 0])):
            torch.testing.assert_close(u, v, rtol=0, atol=0)
        torch.testing.assert_close(e[:, 1], -f[:, 1])

    def test_linear_limit(self):
        tail = FakeTail()
        self.rec["replayed"] = tail.replay(
            self.rec["h"], self.rec["skip"], self.rec["aux"]
        )
        out, s, _ = p.paths(tail, self.rec, [self.net] * 3, self.x, self.vec)
        torch.testing.assert_close(
            out[0], out[1] + out[2] - tail.project(self.rec["replayed"])
        )
        torch.testing.assert_close(s[0], s[1] + s[2])
        self.assertEqual(out.shape, (7, 7, 2))

    def test_nonlinear(self):
        tail = Curve()
        out, _s, _ = p.paths(tail, self.rec, [self.net] * 3, self.x, self.vec)
        diff = out[0] - out[1] - out[2] + tail.project(self.rec["replayed"])
        self.assertGreater(diff.abs().max().item(), 1.0e-6)
        diff.square().sum().backward()
        self.assertGreater(self.net.metric.weight.grad.abs().sum().item(), 0.0)

    def test_off(self):
        out, s, _ = p.paths(Curve(), self.rec, [self.net] * 3, self.x * 0, self.vec)
        self.assertFalse(s.any())
        self.assertFalse(out[4].any())
        self.assertTrue((out[[0, 1, 2, 3, 5, 6]] == self.rec["replayed"][:, :2]).all())

    def test_fit(self):
        rec, _, _ = example(512)
        x = torch.randn(512, 2, 10) * 0.02
        sizes = []
        for mode in p.MODES:
            m, curve = p.fit(
                Curve(), rec, x, torch.ones(512), torch.arange(512) % 2, mode, 6
            )
            self.assertEqual(len(curve), 80)
            sizes.append(sum(v.numel() for v in m.parameters()))
            self.assertFalse(any(v.requires_grad for v in m.parameters()))
        self.assertEqual(len(set(sizes)), 1)
