"""Independent enumeration and invariance tests for blind domain transfer."""

import unittest

import numpy as np
import rtm_trust_shift_math as study


class PriorTest(unittest.TestCase):
    def test_enumeration(self):
        h, b = np.random.default_rng(141201).normal(size=(2, 8)) * 3

        def likelihood(z, p):
            return np.prod(1 - p + p * np.exp(z))

        mass = first = linked = 0.0
        for p in study.GRID:
            for r in (p, 1 - p):
                w = likelihood(h, p) * likelihood(b, r)
                mass += w
                first += r * w
                linked += w * (r == p)
        rates, stay = study.priors(h, b)
        self.assertAlmostEqual(rates["joint"], first / mass)
        self.assertAlmostEqual(stay, linked / mass)

    def test_symmetry(self):
        h, b = np.random.default_rng(141202).normal(size=(2, 8))
        r, p = study.priors(h, b)
        flip, q = study.priors(-h, b)
        self.assertAlmostEqual(r["joint"], flip["joint"])
        self.assertAlmostEqual(p, 1 - q)
        self.assertAlmostEqual(r["joint"], 1 - study.priors(h, -b)[0]["joint"])
        self.assertAlmostEqual(study.priors(h, np.zeros(8))[0]["joint"], 0.5)
        z, _ = study.priors(np.zeros(8), b)
        self.assertAlmostEqual(z["joint"], z["fresh"])

    def test_limits(self):
        h = np.full(8, 1e6)
        r, p = study.priors(h, -h)
        self.assertLess(p, 0.001)
        self.assertLess(r["joint"], r["fresh"])
        self.assertTrue(all(np.isfinite(v) for v in r.values()))
        for rate in (0.0, 1.0):
            pred, _ = study.mix(np.array([-1e6, 1e6]), 1.0, 0.0, rate)
            np.testing.assert_array_equal(pred, [rate, rate])

    def test_prefix(self):
        rng = np.random.default_rng(141203)
        h, b = rng.normal(size=(2, 8))
        odds, a, c = rng.uniform(size=(3, 8, 64))

        def tab():
            x = np.zeros((8, 64, 8))
            x[..., 1] = np.tanh(odds / 2)
            x[..., 2], x[..., 3] = 2 * a - 1, 2 * c - 1
            return study.direct(h, b, x, odds, a, c)

        doc, x, s = tab()
        odds[:, 22:] += 1
        a[:, 22:] = 0
        other, y, t = tab()
        for k, z in doc["predictions"].items():
            np.testing.assert_array_equal(
                np.array(z)[:, :22], np.array(other["predictions"][k])[:, :22]
            )
        np.testing.assert_array_equal(x[:, :22], y[:, :22])
        np.testing.assert_array_equal(s[:, :22], t[:, :22])
