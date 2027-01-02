"""Algebra and causal dependencies using invented matrices, no evaluation data."""

import unittest

import torch
from crew_memory import CHANNELS, Crew, Gate
from torch.nn import functional as F


class MemoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(480301001)
        torch.set_num_threads(1)
        self.token = torch.arange(14)
        self.x = torch.randn(14, 24)
        self.gate = torch.randn(14, 128)
        self.up = torch.randn_like(self.gate)
        self.down = torch.randn(24, 128)
        self.write = torch.randn(14, CHANNELS)
        self.block = Gate(self.x, self.gate, self.up, self.down)
        self.model = Crew(self.block)
        self.past = torch.randint(0, 2, (4, 12, 2))

    def test_exact(self):
        for op in (
            self.block,
            Gate(self.x, self.gate, self.up, self.down, True, torch.rand(24)),
        ):
            changed = self.gate.clone()
            changed[:, op.ix] += self.write * op.scale
            ref = self.x + op.norm(F.linear(op.act(changed) * self.up, self.down))
            torch.testing.assert_close(
                op(self.token, self.write, "inside"), ref, atol=1e-5, rtol=1e-5
            )

            def calc(w, op=op):
                return op(self.token, w, "inside")

            _, tangent = torch.autograd.functional.jvp(
                calc, torch.zeros_like(self.write), self.write
            )
            torch.testing.assert_close(
                op(self.token, self.write, "late"),
                op.out + tangent,
                rtol=1e-5,
                atol=1e-5,
            )

    def test_feedback(self):
        real = self.model.predict(self.past, "inside")
        frozen = self.model.predict(self.past, "hold")
        for a, b in zip(real[:2], frozen[:2], strict=True):
            self.assertTrue((a == b).all())
        self.assertGreater(abs(real[2] - frozen[2]).max(), 1e-7)
        s = self.model.history(self.past, "inside")
        after = self.model.step(s, torch.tensor([4, 5, 5, 4]), feedback=True)
        self.assertFalse(torch.equal(s.cells, after.cells))

    def test_separation(self):
        before = self.model.predict(self.past, "inside")
        self.past[1] ^= 1
        after = self.model.predict(self.past, "inside")
        for a, b in zip(before, after, strict=True):
            self.assertTrue((a[[0, 2, 3]] == b[[0, 2, 3]]).all())
        self.assertFalse((before[2][1] == after[2][1]).all())

    def test_action_order(self):
        r, y, z = self.model.predict(self.past, "inside")
        a, b, c, d = 2, 0, 1, 0
        s = self.model.history(self.past, "inside")
        t = self.model.step(s, torch.full((4,), 4 + 2 * a + b), feedback=True)
        u = self.model.step(t, torch.full((4,), 10 + 2 * c + d), feedback=True)
        torch.testing.assert_close(
            self.model.y(t.h).sigmoid()[:, 0], torch.tensor(y[:, a, b])
        )
        torch.testing.assert_close(
            self.model.z(u.h).sigmoid()[:, 0], torch.tensor(z[:, a, b, c, d])
        )
        self.assertEqual(r.shape, (4, 3))

    def test_gradient(self):
        v = torch.tensor([0, 1, 0, 1])
        self.model.supervise(self.past, v, 1 - v, v, v, 1 - v, "inside").backward()
        for p in (
            self.model.reader.weight,
            self.model.speed.weight,
            self.model.value.weight,
        ):
            self.assertGreater(p.grad.abs().max().item(), 0)
