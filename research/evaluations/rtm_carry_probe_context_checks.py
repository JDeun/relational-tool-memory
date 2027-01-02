"""Check evidence-only routing and ordering independently from language-model weights."""

import unittest
from math import log

import rtm_carry_probe_context as run
import torch


class Fake:
    def __init__(self, j):
        self.j = j

    def score(self, z, kind):
        return z[:, :4, 0] * (1 if kind == "direct" else 2 + self.j)


class Context(unittest.TestCase):
    def setUp(self):
        self.reader = object.__new__(run.Reader)
        self.reader.readers = [Fake(i) for i in (-1, 0, 1)]
        self.x = torch.zeros(6, 2, 8, dtype=torch.float64)
        threshold = log(1.1)
        self.x[:, 1, 6] = self.x.new_tensor([1, threshold, -1, 0, -threshold, -2])

    def test_boundary_and_flip(self):
        expected = torch.tensor([1, 0, -1, 0, 0, -1])
        for name in run.READS:
            route = run.route(self.x, name)
            factor = (
                -1
                if name in ("exchanged", "reverse")
                else 0
                if name == "neutral"
                else 1
            )
            self.assertTrue(torch.equal(route, factor * expected))
            self.assertTrue(
                torch.equal(route, run.route(run.prior.previous.flip(self.x), name))
            )
        self.x[1, 1, 6] = float("nan")
        with self.assertRaises(AssertionError):
            run.direction(self.x)

    def test_order_gradient_and_sparse_batch(self):
        z = torch.arange(96, dtype=torch.float64).reshape(6, 8, 2).requires_grad_()
        d = run.direction(self.x)
        for kind in ("direct", "internal", "exchanged", "neutral"):
            s = self.reader.context_score(z, kind, self.x)
            if kind == "direct":
                expected = torch.stack(
                    [a[:4, 0].roll(int(i)) for a, i in zip(z, d, strict=True)]
                )
            else:
                expected = z[:, :4, 0] * (2 + run.route(self.x, kind)[:, None])
            torch.testing.assert_close(s, expected)
            torch.testing.assert_close(
                self.reader.context_score(z[:1], kind, self.x[:1]), expected[:1]
            )
            grad = torch.autograd.grad(s.sum(), z)[0]
            self.assertTrue((grad[:, :4, 0] > 0).all())

    def test_context_sensitive_fit(self):
        x = torch.stack((self.x, self.x.flip(0)))
        b = torch.zeros(2, 6, 3, 2, dtype=x.dtype)
        b[:, :, 0, 1] = 0.6
        b[:, :, 1, 0] = 0.4
        x[:, :, 0, 0] = 1
        y = torch.ones(6, dtype=x.dtype)
        schedule = torch.tensor([[2, 1, 4, 4, 2], [5, 0, 3, 1, 0]])
        w, loss = run.study.fit(
            self.reader, "internal", (x, b, y), schedule, contextual=True
        )
        self.assertTrue(w.isfinite().all())
        self.assertEqual(len(loss), 2)
        self.assertFalse(torch.equal(w, run.study.net.initial()))
