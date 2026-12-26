"""R817–818. Blind permutation invariance and bounds of the fitted gate."""

import unittest

import numpy as np
import rtm_pair_reassignment as match
import rtm_pair_utility as utility


class Policy(unittest.TestCase):
    def test_complement(self):
        data = match.read()
        for version, d in data.items():
            ref = match.pair.score(match.pair.read()[version])["brier"]["both"]["byPair"][0]
            self.assertAlmostEqual(match.score(d)["scores"]["reference"]["early"], ref)
            paths, c = np.array(d["paths"]), np.array(d["compatibility"])
            perm = [2, 0, 3, 1]
            full = match.predict(paths, c)
            other = match.predict(paths[:, :, perm], c[:, :, perm])
            for key, (p, w) in full.items():
                np.testing.assert_allclose(p, other[key][0])
                np.testing.assert_allclose(w[..., perm], other[key][1])
            np.testing.assert_allclose(full["joint"][1][:, 0], full["joint"][1][:, 1])

    def test_gate(self):
        rng = np.random.default_rng(818)
        x = rng.standard_normal((12, 3, 5))
        d = rng.normal(size=(12, 3))
        d[0] = 0
        residual = -d
        w = utility.gate(x, d, residual, x)
        self.assertTrue(np.all((0 <= w) & (w <= 1)))
        self.assertLess(w.mean(), 0.1)
        residual[0] = 100
        np.testing.assert_allclose(utility.gate(x, d, residual, x), w)
        np.testing.assert_array_equal(utility.gate(x, d, d * 0, x), np.ones_like(d))
