"""Independent small-grid comparisons of reliability mixture ceilings."""

import unittest

import numpy as np
import rtm_trust_cause_source_limit as bound


class Limit(unittest.TestCase):
    def test_shared(self):
        rng = np.random.default_rng(1754)
        p, alt, d, other = rng.random((4, 51))
        y = rng.integers(0, 2, len(p))
        x = np.linspace(0, 1, 10001)[:, None]
        diff = (d + x * (other - d) - y) ** 2 - (p + x * (alt - p) - y) ** 2
        np.testing.assert_allclose(
            bound.shared(p, alt, d, other, y), diff.max(0), rtol=0, atol=3e-9
        )

    def test_history(self):
        rng = np.random.default_rng(1755)
        p, alt = rng.random((2, 2, 3, 5))
        y = rng.integers(0, 2, (2, 1, 5))
        index = np.array([[-1, 0, 0, 1, 1], [-1, -1, 0, 0, 1]])
        mass = np.array([0.1, 0.6, 0.3])
        result = bound.restricted(p, alt, y, mass, index)
        x = np.linspace(0, 1, 10001)[:, None, None, None]
        loss = (p + x * (alt - p) - y) ** 2 * mass[None, None, :, None]
        marginal = loss.sum(2)
        seg = sum((marginal * (index == t)).sum(2).min(0).sum() for t in (-1, 0, 1))
        for k, v in (
            ("path", loss.min(0).sum()),
            ("request", marginal.min(0).sum()),
            ("segment", seg),
            ("history", marginal.sum(2).min(0).sum()),
        ):
            self.assertAlmostEqual(result[k], v / index.size, delta=3e-9)
        null = bound.restricted(p, p, y, mass, index)
        self.assertAlmostEqual(max(null.values()), min(null.values()))

    def test_correction_is_scoped(self):
        mask = np.array([[128, 1]], dtype=np.uint8)
        index = np.array([[-1, 0, 0, 7, 7]])
        got = bound.apply(mask, index, np.zeros((1, 2, 5)), np.ones((1, 5)))
        np.testing.assert_array_equal(got, [[[0, 0, 0, 1, 1], [0, 1, 1, 0, 0]]])
