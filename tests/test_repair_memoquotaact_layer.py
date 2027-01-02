"""Synthetic structural and gradient tests for the early quota adapter."""

import unittest

import torch
from rtm_repair_memoquotaact_layer import Memory, intervention
from torch import nn


class Block(nn.Module):
    def forward(self, hidden_states, multiplier=1, *, offset=0):
        return hidden_states * multiplier + offset


class QuotaMemory(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(8041)
        self.memory = Memory(12)
        self.receipts = torch.tensor([[1, -1, 1, 1, -1], [-1, 1, -1, -1, 1.0]])
        self.positions = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]])
        self.block = Block()
        self.h = torch.randn(2, 7, 12)

    def test_independent_reads_and_revisions(self):
        memory, x = self.memory, self.receipts
        base = memory(x)
        self.assertEqual(base.shape, (2, 4, 12))
        self.assertEqual(base.dtype, torch.float32)
        self.assertTrue((base.abs() <= 1).all())
        self.assertEqual(sum(v.numel() for v in memory.parameters()), 4 * 8 * (6 + 12))
        for j in range(5):
            altered = x.clone()
            altered[:, j] *= -1
            changed = (base != memory(altered)).any(-1)
            expected = torch.tensor([j == k or j >= 3 for k in range(3)] + [True])
            torch.testing.assert_close(changed, expected.expand_as(changed))
        for j in range(3):
            partial = x.clone()
            partial[:, j] = 0
            updated = memory(partial)
            self.assertFalse(updated[:, j].any())
            self.assertTrue((updated[:, 3] != base[:, 3]).any(-1).all())
            partial[:, j] = x[:, j]
            torch.testing.assert_close(memory(partial), base)
        absent = x.clone()
        absent[:, :3] = 0
        self.assertFalse(memory(absent).any())
        single, joint = memory(x, "joint"), memory(x, "individual")
        self.assertFalse(single[:, 3].any())
        self.assertFalse(joint[:, :3].any())
        torch.testing.assert_close(single + joint, base, rtol=0, atol=0)

    def test_writes_are_local_and_non_mutating(self):
        h = self.h.clone()
        h[0, 0] = 0
        saved = h.clone()
        for dtype in (torch.float32, torch.bfloat16):
            x = h.to(dtype)
            expected = x.clone()
            with torch.no_grad():
                writes = self.memory(self.receipts)
                for batch, row in enumerate(self.positions):
                    for slot, token in enumerate(row):
                        vector = x[batch, token].float()
                        rms = vector.square().mean().sqrt()
                        expected[batch, token] = (
                            vector + 0.5 * rms * writes[batch, slot]
                        )
            for named in (True, False):
                with intervention(
                    self.memory, self.receipts, self.block, self.positions, scale=0.5
                ):
                    if named:
                        result = self.block(hidden_states=x, multiplier=2, offset=1)
                    else:
                        result = self.block(x, 2, offset=1)
                torch.testing.assert_close(result, expected * 2 + 1)
                torch.testing.assert_close(x, saved.to(dtype), rtol=0, atol=0)
                torch.testing.assert_close(self.block(x), x, rtol=0, atol=0)
                self.assertFalse(self.block._forward_pre_hooks)

    def test_downstream_gradient_and_ablation(self):
        # The last token can read prior states through a causal cumulative sum.
        for drop in (None, "joint", "individual"):
            self.memory.zero_grad(set_to_none=True)
            h = self.h.clone().requires_grad_()
            with intervention(
                self.memory, self.receipts, self.block, self.positions, drop
            ):
                out = self.block(h)
            torch.testing.assert_close(out[:, -1], h[:, -1], rtol=0, atol=0)
            out.cumsum(1)[:, -1].square().sum().backward()
            self.assertTrue(h.grad.isfinite().all())
            for i in range(4):
                active = drop is None or (drop == "joint") == (i < 3)
                for layer in (self.memory.encode[i], self.memory.write[i]):
                    for parameter in layer.parameters():
                        self.assertTrue(parameter.grad.isfinite().all())
                        self.assertEqual(bool(parameter.grad.any()), active)
                if i < 3:
                    grad = self.memory.encode[i].weight.grad[:, :3]
                    self.assertFalse(grad[:, torch.arange(3) != i].any())

    def test_invalid_inputs(self):
        for width, rank in ((0, 8), (3, -1), (True, 8)):
            with self.assertRaises(ValueError):
                Memory(width, rank)
        x = self.receipts
        for bad in (x.long(), x.double(), x[:0], x[:, :4], x[0], 2 * x, x * torch.nan):
            with self.assertRaises(ValueError):
                self.memory(bad)
        with self.assertRaises(ValueError):
            self.memory(x, "all")
        pos = self.positions
        for bad in (
            pos[:1],
            pos[:, :3],
            pos.int(),
            pos.to("meta"),
            pos - 1,
            pos + 1,
            pos.flip(1),
            torch.zeros_like(pos),
            torch.tensor([[0, 1, 3, 4]] * 2),
        ):
            with (
                self.assertRaises(ValueError),
                intervention(self.memory, x, self.block, bad),
            ):
                self.block(self.h)
            self.assertFalse(self.block._forward_pre_hooks)

    def test_failure_cleanup(self):
        args = (self.memory, self.receipts, self.block, self.positions)
        for h in (
            self.h[:1],
            self.h[:, :, :-1],
            self.h[0],
            self.h.long(),
            self.h.to("meta"),
        ):
            with self.assertRaises(ValueError), intervention(*args):
                self.block(h)
            self.assertFalse(self.block._forward_pre_hooks)
        for calls in (0, 2):
            with self.assertRaises(ValueError), intervention(*args):
                for _ in range(calls):
                    self.block(self.h)
            self.assertFalse(self.block._forward_pre_hooks)
        with self.assertRaisesRegex(RuntimeError, "downstream"), intervention(*args):
            self.block(self.h)
            raise RuntimeError("downstream failure")
        self.assertFalse(self.block._forward_pre_hooks)
