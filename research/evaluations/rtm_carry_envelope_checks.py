"""R1615. Exhaustive verification on a small simplex with a decreasing tool map."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_envelope as study


class Envelopes(unittest.TestCase):
    def test_enumerate(self):
        rng = np.random.default_rng(161501)
        n = 3
        none = rng.uniform(size=(n, 2))
        live = np.zeros((n, 2, n, n, 2))
        for t in range(n):
            i, j = np.triu_indices(t + 1)
            live[t, :, i, j] = rng.uniform(size=(len(i), 2, 2))
        cells = study.decay.activity.indicator(none, live)
        scores = rng.normal(size=(3, n, 3))
        u = np.array([0.1, 0.9, 0.5])
        v = 1 - u
        weights = study.decay.retention(np.array([0, 0.2, 0.9]), 0.2)[0]
        flags = np.array([[False, False, False], [False, True, True]])
        limits = study.envelope(cells, scores, flags, weights, u, v)[0]
        np.testing.assert_allclose(limits[0, :, 0], limits[0, :, 1], atol=1e-12)
        for choices in product(range(-3, 4), repeat=2):
            s = scores[:1].copy()
            for t, k in enumerate(choices, 1):
                s[0, t] = scores[abs(k) - 1, t] * np.sign(k)
            p = study.decay.predict(cells, s, weights[None])[0, 0]
            study.check(limits[1], u + (v - u) * p)
            if choices == (1, 1):
                np.testing.assert_allclose(u + (v - u) * p, limits[0, :, 0], atol=1e-12)
        bad = limits[1, :, 1] + 1e-5
        with self.assertRaises(AssertionError):
            study.check(limits[1], bad)
