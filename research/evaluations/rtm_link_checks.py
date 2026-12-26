"""Check two-way assignments, excluded twins, gradients and leakage barriers."""

import itertools
import math
import unittest

import numpy as np
import rtm_link_direct as study
import torch


class Assignment(unittest.TestCase):
    def test_explicit(self):
        c = np.array([1, 2, 2, 1, 4, 4, 1, 4])
        twin = np.arange(len(c)) ^ 1
        obj = study.fit.Assignment(c, twin, "cpu")
        rng = np.random.default_rng(1166)
        for p in (rng.uniform(size=8), rng.integers(2, size=8).astype(float)):
            expected = []
            for i, j in itertools.combinations(range(8), 2):
                if twin[i] == j:
                    continue
                table = np.ones((2, 12))
                for k in set(range(8)) - {i, j, twin[i], twin[j]}:
                    table[:, c[k]] += 0.5 * np.array([1 - p[k], p[k]])
                loss = 0
                for a, b in itertools.product((0, 1), repeat=2):
                    good = table[a, c[i]] * table[b, c[j]]
                    bad = table[b, c[i]] * table[a, c[j]]
                    prob = (p[i] if a else 1 - p[i]) * (p[j] if b else 1 - p[j])
                    loss += prob * math.log1p(bad / good)
                expected.append(loss)
            for prob in (p, 1 - p):
                self.assertAlmostEqual(
                    float(obj.loss(torch.tensor(prob))), np.mean(expected), places=12
                )
        x = torch.tensor(rng.uniform(size=8), requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(obj.loss, (x,)))

    def test_finite(self):
        obj = study.fit.Assignment([0, 1, 0, 3, 1, 0], np.arange(6) ^ 1, "cpu")
        train = np.array([-1, -1, -1, 1, 1, 1.0], float)
        controls = study.finite(obj, train, train)
        for a, b, meta in controls.values():
            self.assertEqual(meta["loss"][meta["chosen"]], min(meta["loss"]))
            np.testing.assert_array_equal(a, b)
        self.assertEqual(controls["codebook"][2]["options"], 2048)

    def test_blind(self):
        rng = np.random.default_rng(1165)
        x = rng.dirichlet(np.ones(8), size=(192, 64, 2)).reshape(192, 64, 16) / 2
        before = study.data.subset({"x": x, "y": np.ones(5)}, False)
        x[:, 32:] = np.nan
        self.assertEqual(before, study.data.subset({"x": x}, False))
