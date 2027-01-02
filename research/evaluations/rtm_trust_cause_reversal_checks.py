"""Compare marginal forecasts against explicit histories."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_cause_reversal as rev


class Reversal(unittest.TestCase):
    def test_paths(self):
        n = np.arange(8)
        seen = n >= 0
        q = np.stack([np.linspace(0.1, 0.8, 8), np.linspace(0.9, 0.2, 8)])
        z = np.zeros((3, 8, 4, 2))
        z[:, :, 0, 1] = np.stack(
            [np.full(8, 0.9), np.full(8, 0.1), q[0] * 0.9 + q[1] * 0.1]
        )
        z[:, :, 0, 0] = 1 - z[:, :, 0, 1]
        y = n % 2
        extra = rev.extra(n, seen, q, z)
        _, pol = rev.seal.forecast(
            n,
            seen,
            q,
            z,
            np.zeros((len(rev.seal.run.fit.ARMS), 2, 8)),
            np.zeros((3, 2, 8)),
        )
        for changed in (True, False):
            got = rev.losses(n, seen, q, z, pol, y, changed)
            ref = {k: np.zeros(8) for k in ("last", "reset", "updated")}
            for a, b in (rev.rates, rev.rates[::-1]):
                rates = np.array([a] * 4 + [b if changed else a] * 4)
                for bits in product(range(2), repeat=8):
                    mass = np.prod(np.where(bits, rates, 1 - rates)) / 2
                    for j, k in enumerate(bits):
                        starts = {
                            "last": max(0, j - 1),
                            "reset": 4 if j >= 4 else 0,
                            "updated": 0,
                        }
                        for name, t in starts.items():
                            pred = (
                                pol["updated"][k, sum(bits[t:j]), j]
                                if t == 0
                                else extra[name][k, sum(bits[t:j]), j]
                            )
                            ref[name][j] += mass * (pred - y[j]) ** 2
            for k, v in ref.items():
                np.testing.assert_allclose(got[k], v, rtol=0, atol=1e-12)
