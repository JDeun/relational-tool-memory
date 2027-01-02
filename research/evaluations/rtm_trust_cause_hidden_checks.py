"""Enumerate the full outcome space independently of prefix likelihoods."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_cause_hidden as hidden


class Hidden(unittest.TestCase):
    def test_prefixes(self):
        seq = np.array(list(product((0, 1), repeat=8)))
        weight = np.zeros(len(seq))
        for boundary in range(1, 9):
            for low, high in ((0.01, 0.25), (0.25, 0.01)):
                r = np.array([low] * boundary + [high] * (8 - boundary))
                weight += np.where(seq, r, 1 - r).prod(1) * (
                    1 / 4 if boundary == 8 else 1 / 28
                )
        for n in range(8):
            h, prob, _, out = hidden.histories(n)
            p = weight.reshape(len(h), -1).sum(1)
            y = (weight * seq[:, n]).reshape(len(h), -1).sum(1)
            np.testing.assert_allclose(prob.sum((0, 1)), p, atol=1e-13, rtol=0)
            np.testing.assert_allclose(out["ordered"], y / p, atol=1e-13, rtol=0)
            for k in range(n + 1):
                mask = h.sum(-1) == k
                np.testing.assert_allclose(
                    out["count"][mask],
                    y[mask].sum() / p[mask].sum(),
                    atol=1e-13,
                    rtol=0,
                )

    def test_rules(self):
        for t in (0, 1):
            _, _, _, out = hidden.histories(t)
            np.testing.assert_allclose(out["ordered"], out["count"])
        _, _, _, out = hidden.histories(7)
        self.assertAlmostEqual(out["count"][1], out["count"][64])
        self.assertGreater(out["ordered"][1], out["ordered"][64])
        self.assertGreater(hidden.report()["countMinusOrdered"], 0)
