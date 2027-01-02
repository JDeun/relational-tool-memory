"""Check exact action marginals, gradient, and information available to each choice."""

import unittest
from itertools import combinations

import numpy as np
import rtm_trust_cause_three_score as grade
import torch

learn = grade.learn


class Three(unittest.TestCase):
    def test_gradient(self):
        m = (
            torch.linspace(-1, 1, 24, dtype=torch.float64)
            .reshape(8, 3)
            .requires_grad_()
        )
        terms = []
        for selected in combinations(range(8), 3):
            p = m.new_tensor(1.0)
            left = 3
            used = torch.zeros(8, dtype=m.dtype)
            for t in range(8):
                if left == 0:
                    break
                chance = 1.0 if left == 8 - t else torch.sigmoid(4 * m[t, left - 1])
                if t in selected:
                    p = p * chance
                    left -= 1
                    used[t] = 1.0
                else:
                    p = p * (1 - chance)
            terms.append(p * used)
        full = sum(terms)
        marginal = learn.chances(m)
        torch.testing.assert_close(marginal, full)
        loss = torch.arange(8, dtype=m.dtype)
        a = torch.autograd.grad(marginal @ loss, m)[0]
        b = torch.autograd.grad(full @ loss, m)[0]
        torch.testing.assert_close(a, b)
        assert a.abs().max() > 0

    def test_single(self):
        x = torch.linspace(-1, 2, 24, dtype=torch.float64).reshape(3, 8)
        torch.testing.assert_close(learn.chances(x[..., None]), learn.fit.chances(x))

    def test_hard(self):
        m = torch.ones((2, 256, 8, 3))
        v = torch.zeros((2, 2, 8))
        np.testing.assert_array_equal(learn.choose(m, v), 7)
        np.testing.assert_array_equal(learn.choose(-m, v), 224)
        m[0, 5, 0, 2] = -1
        with self.assertRaises(AssertionError):
            learn.choose(m, v)

    def test_replay(self):
        raw = tuple(
            v[:2] if k < 2 else v[:, :2] for k, v in enumerate(learn.early.read(True))
        )
        y = np.zeros((2, 64))
        loss, gain, _ = learn.fit.study.paths(raw, y)
        mask = np.full((2, 256), 7, np.uint8)
        out = grade.realized(loss, gain, raw[1], mask)
        hit = np.isin(raw[1], [0, 1, 2])
        np.testing.assert_allclose(out[hit], raw[3][0][hit] ** 2)
        with self.assertRaises(AssertionError):
            grade.realized(loss, gain, raw[1], mask * 0)
