"""Synthetic checks for paired sampling, optimizer schedules and logit gradients."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    import rtm_repair_memodayfocus_fit as focus


class Tail:
    width = 6

    @staticmethod
    def replay(h, skip, aux):
        return torch.tanh(h + skip) + aux

    @staticmethod
    def project(x):
        return x[:, :2]


def inspect_adam(rates, initial):
    class Inspect(torch.optim.AdamW):
        def step(self):
            group = self.param_groups[0]
            rates.append(group["lr"])
            if not initial:
                w = group["params"][0]
                initial.extend(
                    [w.detach().clone(), w.grad.clone(), group["weight_decay"]]
                )
            return super().step()

    return Inspect


@unittest.skipIf(torch is None, "Requires torch")
class FocusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        generator = torch.Generator().manual_seed(81)
        self.tail = Tail()
        self.rec = {
            k: torch.randn(128, self.tail.width, generator=generator)
            for k in ("h", "skip", "aux")
        }
        ids = torch.randperm(128, generator=generator)
        self.swap = ids.argsort()[ids ^ 1]
        self.y = torch.tensor([[1, 1, -1, -1], [1, -1, 1, -1]])[ids % 2]

    def test_batch_pairings_replacement_and_counts(self):
        before = torch.random.get_rng_state()
        p, c = focus.batches(123, self.swap.numpy())
        torch.testing.assert_close(before, torch.random.get_rng_state())
        for value in (p, c):
            self.assertEqual(value.shape, (384, 128))
            self.assertEqual(value.device.type, "cpu")
            self.assertEqual(value.dtype, torch.int64)
        torch.testing.assert_close((p, c), focus.batches(123, self.swap))
        self.assertFalse(torch.equal(p, focus.batches(124, self.swap)[0]))
        self.assertLess(p[0, :64].unique().numel(), 64)
        self.assertEqual(p[:, :64].unique().numel(), 128)
        torch.testing.assert_close(p[:, 64:], self.swap[p[:, :64]])
        first = c[:, :64]
        conflict = (first // 2) != (first % 2)
        self.assertTrue((conflict.sum(1) == 48).all())
        torch.testing.assert_close(c[:, 64:], 2 * (first % 2) + first // 2)
        self.assertEqual(first.unique().numel(), 4)
        labels = self.y[p, c]
        torch.testing.assert_close(labels[:, :64], labels[:, 64:])

    def test_initial_gradient_and_training_schedule(self):
        p, c = focus.batches(23, self.swap)
        ids, code = p[0], c[0]
        s = 1.0 - 2.0 * torch.stack((code // 2, code % 2), dim=1)
        train = self.rec["h"]
        h = train[ids]
        labels = (self.y[ids[:64], code[:64]] == 1).float()
        for mode in ("internal", "matched"):
            rates, initial = [], []

            with (
                patch.object(torch.optim, "AdamW", inspect_adam(rates, initial)),
                torch.random.fork_rng(devices=[]),
                torch.no_grad(),
            ):
                trained, loss = focus.fit(
                    self.tail, self.rec, self.y, 23, mode, self.swap
                )
            self.assertEqual(trained.shape, (2, self.tail.width))
            self.assertFalse(trained.requires_grad or loss.requires_grad)
            self.assertEqual(loss.shape, (384,))
            self.assertTrue(
                torch.isfinite(loss).all() and torch.isfinite(trained).all()
            )
            self.assertFalse(torch.equal(initial[0], trained))
            self.assertEqual(initial[2], 0.01)
            np.testing.assert_allclose(
                rates, [0.004] * 256 + [0.0014] * 96 + [0.00049] * 32
            )
            w = (
                torch.randn(
                    2, self.tail.width, generator=torch.Generator().manual_seed(23)
                )
                * 0.01
            )
            torch.testing.assert_close(initial[0], w)
            w.requires_grad_()
            if mode == "internal":
                step = (s @ w) * h.square().mean(1, keepdim=True).sqrt()
                base = h + self.rec["skip"][ids]
                delta = torch.tanh(base + step) - torch.tanh(base - step)
                z = delta[:, 0] - delta[:, 1]
            else:
                center = h - train.mean(0)
                z = ((center / center.norm(dim=1, keepdim=True)) * (s @ w)).sum(1)
            paired = z.reshape(2, 64).mean(0)
            expected = torch.nn.functional.softplus((1 - 2 * labels) * paired).mean()
            grad = torch.autograd.grad(expected, w)[0]
            torch.testing.assert_close(loss[0], expected)
            torch.testing.assert_close(initial[1], grad, atol=1e-7, rtol=1e-5)

    def test_reject_invalid_pairings_and_labels(self):
        for bad in (
            self.swap[:-1],
            self.swap.int(),
            self.swap + 1,
            self.swap - 1,
            torch.arange(128),
            torch.arange(128).roll(1),
        ):
            with self.assertRaises(ValueError):
                focus.batches(23, bad)
        for j in range(4):
            bad = self.y.clone()
            bad[0, j] *= -1
            with self.assertRaises(ValueError):
                focus.fit(self.tail, self.rec, bad, 23, "internal", self.swap)
        for bad in (self.y[:-1], self.y[:, :3], self.y * 2, self.y.bool()):
            with self.assertRaises(ValueError):
                focus.fit(self.tail, self.rec, bad, 23, "matched", self.swap)
        with self.assertRaises(ValueError):
            focus.fit(self.tail, self.rec, self.y, 23, "unknown", self.swap)
