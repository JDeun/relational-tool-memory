"""All eight-read count states and independent checks on predictive risk."""

import unittest
from fractions import Fraction
from itertools import product
from math import prod

import numpy as np
from rtm_repair_memodaypartial_exact import benchmark, replay
from rtm_repair_memodaytwincache_exact import _site, value


def reference(state):
    """Mix exact shared and independent laws per site before conditioning."""
    weights = []
    marked = []
    for regime in ((1, 12), (12, 1)):
        for rho in (0, Fraction(1, 2), 1):
            terms = [
                tuple((1 - rho) * a + rho * b for a, b in zip(x, y, strict=True))
                for x, y in zip(_site(regime, False), _site(regime, True), strict=True)
            ]
            w = prod(sum(v) ** n for n, v in zip(state, terms[1:], strict=True))
            weights.append(w)
            marked.append([w * v[1] / sum(v) if sum(v) else 0 for v in terms])
    z = sum(weights)
    p = [float(sum(m) / z) for m in zip(*marked, strict=True)]
    return np.array(p), float(sum(weights[3:]) / z)


class JointReplay(unittest.TestCase):
    def test_all_terminals(self):
        states = [
            s
            for s in product(range(9), range(9), range(5), range(5), range(5))
            if s[0] + s[1] + 2 * sum(s[2:]) == 8
        ]
        self.assertEqual(len(states), 105)
        rng = np.random.default_rng(102)
        x = np.array(
            [rng.permutation(np.repeat(range(6), (32 - sum(s), *s))) for s in states],
            np.uint8,
        )
        p, regime = replay(x.reshape(3, 5, 7, 32))
        self.assertEqual(p.shape, (3, 5, 7, 32))
        self.assertEqual(regime.shape, (3, 5, 7))
        self.assertEqual(p.dtype, np.float64)
        self.assertEqual(regime.dtype, np.float64)
        for i, state in enumerate(states):
            q, r = reference(state)
            np.testing.assert_array_equal(p.reshape(-1, 32)[i], q[x[i]])
            self.assertEqual(regime.flat[i], r)
            self.assertEqual(r == 0.5, sum(state[2:]) == 0)
            np.testing.assert_array_equal(q[x[i]] == 0.5, (x[i] == 2) & (r == 0.5))

    def test_reversal(self):
        x = np.array([3, 4, 5, 5] + [0] * 28, np.uint8)
        p, r = replay(x)
        self.assertEqual(r.shape, ())
        self.assertAlmostEqual(p[2], 0.3991303119957045)
        self.assertEqual(p[2], p[3])
        self.assertGreater(float(r), 0)
        self.assertLess(float(r), 1)

    def test_invalid(self):
        x = np.array([1] * 8 + [0] * 24, np.uint8)
        for v in (x[:-1], x.astype(float), x * 0, x * 3, x * 6, x[0]):
            with self.assertRaises(ValueError):
                replay(v)

    def test_benchmark(self):
        data = benchmark()
        for k, v in data.items():
            self.assertEqual(v.shape, (3,) if k in ("changed", "split") else (3, 3))
            self.assertEqual(v.dtype, np.float64)
            self.assertTrue(np.isfinite(v).all())
        self.assertEqual(data["sourceHits"][0, 0], float(value("dp")))
        np.testing.assert_allclose(
            data["sourceHits"],
            [
                [26.31656026, 26.30910323, 26.31656026],
                [25.97376416, 25.99907226, 25.99907226],
                [25.5, 25.5, 25.5],
            ],
            atol=1e-8,
            rtol=0,
        )
        np.testing.assert_allclose(
            data["excessBrier"], data["brier"] - data["brier"][:, 2:], atol=1e-14
        )
        np.testing.assert_allclose(
            data["excessBrier"],
            [
                [0, 0.12046280, 0],
                [0.14321484, 0.00607555, 0],
                [0.58141198, 0.08002977, 0],
            ],
            atol=1e-8,
            rtol=0,
        )
        np.testing.assert_allclose(
            data["changed"], [0.04289971, 0.05619797, 0], atol=1e-8
        )
        np.testing.assert_allclose(
            data["split"], [0.45021504, 0.26143300, 0], atol=1e-8
        )
