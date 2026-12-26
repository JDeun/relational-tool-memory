"""Invariants only, with no task targets, checkpoints or text."""

import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "CPU torch unavailable")
class Refinement(unittest.TestCase):
    def setUp(self):
        from rtm_repair_memoday_loop_candidate import RefineWrite

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(973601)
            self.layer = RefineWrite(16)
            self.x = torch.randn(2, 8, 16)
            self.y = torch.randn_like(self.x)
            self.mask = torch.arange(16).view(2, 8) % 2 == 0
        self.clean = self.x.clone()
        self.first = self.y.clone()

    def apply(self, k):
        return self.layer(self.x, self.y, self.mask, k)

    def test_identity(self):
        for k in range(1, 5):
            self.assertTrue(
                torch.equal(
                    self.apply(k), torch.where(self.mask[..., None], self.y, self.x)
                )
            )
        self.assertTrue(torch.equal(self.x, self.clean))
        self.assertTrue(torch.equal(self.y, self.first))

    def test_learnable_and_reversible(self):
        self.apply(2).square().mean().backward()
        grad = self.layer.update.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        torch.optim.SGD(self.layer.parameters(), lr=0.1).step()
        initial = self.apply(1)
        self.assertTrue(torch.equal(initial[self.mask], self.first[self.mask]))
        changed = self.apply(2)
        self.assertFalse(torch.equal(initial, changed))
        self.assertTrue(torch.equal(changed[~self.mask], self.x[~self.mask]))
        self.assertTrue(
            torch.equal(
                self.layer(self.x, self.x, torch.zeros_like(self.mask), 2), self.x
            )
        )
        self.assertTrue(torch.equal(changed, self.apply(2)))
        self.assertTrue(torch.equal(self.x, self.clean))

    def test_budgets_and_inputs(self):
        for k in (0, True, 1.0, 5):
            with self.assertRaises(ValueError):
                self.apply(k)
        with self.assertRaises(ValueError):
            self.layer(self.x, self.y, self.mask.float(), 2)
