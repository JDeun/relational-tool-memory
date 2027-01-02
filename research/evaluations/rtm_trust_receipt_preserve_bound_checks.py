"""Compare the quadratic envelope with independent label and strength searches."""

import unittest

import numpy as np
import rtm_trust_receipt_preserve_bound as bound


class EnvelopeTests(unittest.TestCase):
    def test_equal(self):
        a = np.ones((2, 4))
        for b in bound.envelope(a, a * 0.5, a * 0.5, 0.1):
            np.testing.assert_array_equal(b, 0.0)

    def test_grid(self):
        rng = np.random.default_rng(181601)
        base, x, y = rng.random((3, 2, 23))
        step = np.linspace(0, 1, 4097)[:, None, None]
        px = base + step * (x - base)
        py = base + step * (y - base)
        for e in (0.01, 0.1, 0.25):
            fixed, scaled = bound.envelope(base, x, y, e)
            cases = []
            for label in (0, 1):
                gap = (py - label) ** 2 - (px - label) ** 2
                cases.append((1 - e) * gap[:, 0] + e * gap[:, 1])
            best = np.maximum(*cases)
            np.testing.assert_allclose(fixed, best[-1], atol=1e-12, rtol=0)
            self.assertTrue((scaled >= best.max(0) - 1e-12).all())
            np.testing.assert_allclose(scaled, best.max(0), rtol=0, atol=2e-8)
