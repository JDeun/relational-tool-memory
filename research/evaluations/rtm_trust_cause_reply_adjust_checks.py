"""Small exact checks for timing, integration and learned reliability odds."""

import itertools
import unittest

import numpy as np
import rtm_trust_cause_reply_adjust_score as study
import torch

hist = study.hist


class DelayChecks(unittest.TestCase):
    def test_prefix_only(self):
        steps = np.array([[-1, -1, 2, 2, 4, 5, 5, 7]])
        n = hist.completed(steps)
        np.testing.assert_array_equal(n, [[0, 0, 0, 0, 1, 2, 2, 3]])
        for i in range(1, 9):
            np.testing.assert_array_equal(hist.completed(steps[:, :i]), n[:, :i])

    def test_calls_not_requests(self):
        table = hist.posterior(np.arange(8))["updated"]
        self.assertAlmostEqual(table[0, 0], 0.13)
        self.assertAlmostEqual(table[1, 1], (0.01**2 + 0.25**2) / (0.01 + 0.25))
        self.assertGreater(table[1, 1], table[0, 1])
        self.assertLess(table[0, 7], table[0, 1])

    def test_integrated_matches_sequence_enumeration(self):
        y = np.zeros((2, 2))
        n = np.array([[0, 2], [3, 7]])
        p = np.random.default_rng(1715).random((2, 8, *n.shape))
        r = 0.25
        mass = hist.event_mass(n, r)
        result = study.integrate(p, y, mass)
        for index in np.ndindex(n.shape):
            expected = 0.0
            for seq in itertools.product(range(2), repeat=int(n[index]) + 1):
                a = sum(seq)
                expected += (
                    r**a
                    * (1 - r) ** (len(seq) - a)
                    * p[(seq[-1], sum(seq[:-1]), *index)] ** 2
                )
            self.assertAlmostEqual(expected, result[index])

    def test_output_removal_and_gradient(self):
        w = torch.tensor([0.0, 0.1, 0.5, 1.0], dtype=torch.float64)
        s = torch.zeros_like(w, requires_grad=True)
        out = study.fit.adjust(w, s)
        torch.testing.assert_close(out, w)
        out.sum().backward()
        torch.testing.assert_close(s.grad, w * (1 - w))

    def test_constant_rate_broadcast(self):
        q = np.array([0.1, 0.3])[:, None, None]
        seen = np.array([[True], [True], [False]])
        w = hist.recover(q, 0.13, seen)
        self.assertEqual(w.shape, (2, 3, 1))
        np.testing.assert_array_equal(w[:, 2], 0)
        self.assertGreater(w[0, 0, 0], w[1, 0, 0])
