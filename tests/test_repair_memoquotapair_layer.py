"""Synthetic checks for the pairwise joint encoder and inherited intervention."""

import unittest
from itertools import combinations, product

import torch
from rtm_repair_memoquotaact_layer import Memory as BaseMemory
from rtm_repair_memoquotapair_layer import Memory, intervention
from torch import nn


class PairMemory(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(804101)
        self.original = BaseMemory(12)
        torch.manual_seed(804101)
        self.memory = Memory(12)
        self.x = torch.tensor(list(product((-1.0, 1.0), repeat=5)))
        self.block = nn.Identity()
        self.h = torch.randn(32, 6, 12)
        self.positions = torch.arange(4).expand(32, -1)
        self.readout = nn.Linear(12, 3).requires_grad_(False)

    def logits(self, memory):
        with intervention(memory, self.x, self.block, self.positions):
            residual = self.block(self.h)
        return self.readout(residual.cumsum(1)[:, -1])

    def test_seeded_initial_equivalence(self):
        before = self.original.state_dict()
        after = self.memory.state_dict()
        self.assertEqual(set(after) - set(before), {"encode.3.cross.weight"})
        for name in before:
            self.assertTrue(torch.equal(before[name], after[name]))
        cross = self.memory.encode[3].cross
        self.assertEqual(cross.weight.shape, (8, 10))
        self.assertIsNone(cross.bias)
        self.assertFalse(cross.weight.any())
        self.assertTrue(
            torch.equal(self.logits(self.original), self.logits(self.memory))
        )
        for drop in (None, "individual", "joint"):
            self.assertTrue(
                torch.equal(self.original(self.x, drop), self.memory(self.x, drop))
            )

    def test_every_product_once_before_tanh(self):
        memory = Memory(7, rank=10)
        layer = memory.encode[3]
        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.zero_()
            layer.cross.weight.copy_(torch.eye(10))
        # Cover missing fields as well as both possible signs.
        x = torch.tensor(list(product((-1.0, 0.0, 1.0), repeat=5)))
        products = torch.stack(
            [x[:, i] * x[:, j] for i, j in combinations(range(5), 2)], 1
        )
        self.assertTrue(torch.equal(layer(x), products))
        expected = memory.write[3](products.tanh()).tanh()
        expected[(x[:, :3] == 0).all(1)] = 0
        torch.testing.assert_close(memory(x)[:, 3], expected)

    def test_train_only_cross_and_drop(self):
        cross = self.memory.encode[3].cross
        optimizer = torch.optim.SGD(cross.parameters(), lr=0.1)
        self.logits(self.memory).square().sum().backward()
        self.assertTrue(cross.weight.grad.isfinite().all())
        self.assertTrue(cross.weight.grad.abs().sum(0).gt(0).all())
        optimizer.step()
        updated = self.memory(self.x)
        original = self.original(self.x)
        self.assertTrue(torch.equal(updated[:, :3], original[:, :3]))
        self.assertFalse(torch.equal(updated[:, 3], original[:, 3]))
        self.assertTrue(
            torch.equal(self.memory(self.x, "joint"), self.original(self.x, "joint"))
        )
        joint = self.memory(self.x, "individual")
        self.assertFalse(joint[:, :3].any())
        self.assertTrue(torch.equal(joint[:, 3], updated[:, 3]))

    def test_no_past_leak_after_removal(self):
        with torch.no_grad():
            self.memory.encode[3].cross.weight.fill_(0.125)
        full = self.memory(self.x)
        revised = self.x.clone()
        revised[:, 0] = 0
        removed = self.memory(revised)
        self.assertFalse(removed[:, 0].any())
        self.assertTrue(torch.equal(removed[:, 1:3], full[:, 1:3]))
        # Adjacent halves differ only in their original past receipt.
        self.assertTrue(torch.equal(removed[:16], removed[16:]))
        removed[:, 3].sum().backward()
        grad = self.memory.encode[3].cross.weight.grad
        self.assertFalse(grad[:, :4].any())
        self.assertTrue(grad[:, 4:].any())
        self.assertTrue(torch.equal(self.memory(self.x), full))
        revised[:, :3] = 0
        self.assertFalse(self.memory(revised).any())
