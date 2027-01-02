"""Independent conditional-probability program for the integer certificate."""

import unittest
from fractions import Fraction
from functools import cache
from math import prod

import numpy as np
from rtm_repair_memodaycausedp_data import reachable
from rtm_repair_memodaycopyplan_exact import check
from rtm_repair_memodaypartial_exact import benchmark
from rtm_repair_memodaytwincache_exact import _branches, _site, _spent, best


def reference():
    states = reachable()
    laws = []
    for regime in ((1, 12), (12, 1)):
        for r in (0, Fraction(1, 2), 1):
            laws.append(
                [
                    tuple((1 - r) * u + r * v for u, v in zip(x, y, strict=True))
                    for x, y in zip(
                        _site(regime, False), _site(regime, True), strict=True
                    )
                ]
            )
    weights = {
        s: [
            prod(sum(pair) ** n for n, pair in zip(s, law[1:], strict=True))
            for law in laws
        ]
        for s in states
    }
    mass = {s: sum(row) for s, row in weights.items()}
    posterior = np.full((len(states), 6), np.nan)
    actions = np.full((3, len(states)), -1, np.int8)
    ties = []

    @cache
    def solve(s):
        i = states.index(s)
        if _spent(s) == 8:
            hits = loss = 0
            for k, n in enumerate((32 - sum(s), *s)):
                if not n:
                    continue
                p = (
                    sum(
                        w * law[k][1] / sum(law[k])
                        for w, law in zip(weights[s], laws, strict=True)
                        if w
                    )
                    / mass[s]
                )
                posterior[i, k] = float(p)
                hits += n * max(p, 1 - p)
                loss += n * p * (1 - p)
            return hits, loss

        values = {}
        for a in range(3):
            if not a or s[a - 1]:
                children = [t for _, t in _branches(s, a, False)]
                values[a] = tuple(
                    sum(mass[t] / mass[s] * solve(t)[j] for t in children)
                    for j in (0, 1)
                )
        actions[0, i] = best(s)[1]
        for j, objective in enumerate((max, min)):
            optimum = objective(v[j] for v in values.values())
            winners = [a for a in values if values[a][j] == optimum]
            actions[j + 1, i] = min(winners)
            if len(winners) > 1:
                ties.append((j + 1, i, max(winners)))
        return tuple(values[actions[j + 1, i]][j] for j in (0, 1))

    optima = solve((0,) * 5)
    return np.array(states), actions, posterior, optima, ties


class CopyPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states, cls.actions, cls.posterior, cls.optima, cls.ties = reference()

    def test_expectations(self):
        out = check(self.states, self.actions, self.posterior)
        self.assertEqual(out.shape, (3, 3, 2))
        self.assertEqual(out.dtype, np.float64)
        self.assertTrue(np.isfinite(out).all())
        old = benchmark()
        np.testing.assert_array_equal(out[0, :, 0], old["sourceHits"][:, 1])
        np.testing.assert_array_equal(out[0, :, 1], old["brier"][:, 1])
        for j, val in enumerate(self.optima):
            self.assertAlmostEqual(out[1 + j, :, j].mean(), float(val), places=13)
        np.testing.assert_allclose(
            out[1:],
            [
                [[26.2941452, 4.3344640], [26.0265559, 4.5387552], [25.5, 4.9442668]],
                [[26.3100224, 4.2947384], [25.9955931, 4.5560750], [25.5, 4.9143884]],
            ],
            atol=1e-7,
            rtol=0,
        )

    def test_ties_and_wrong_actions(self):
        self.assertTrue(self.ties)
        for j, i, a in [*self.ties[:2], (0, 0, 1), (1, 0, 2), (2, -1, 0)]:
            bad = self.actions.copy()
            bad[j, i] = a
            with self.assertRaises(ValueError):
                check(self.states, bad, self.posterior)

    def test_used_posteriors(self):
        for k in range(6):
            bad = self.posterior.copy()
            i = np.flatnonzero(np.isfinite(bad[:, k]))[0]
            bad[i, k] = np.nan if k == 0 else bad[i, k] + 0.01
            with self.assertRaises(ValueError):
                check(self.states, self.actions, bad)

    def test_tables(self):
        s, a, p = self.states, self.actions, self.posterior
        for inputs in (
            (s[::-1], a, p),
            (s.astype(float), a, p),
            (s, a[:2], p),
            (s, a.astype(float), p),
            (s, a, p[:, :5]),
            (s, a, p.astype(np.float32)),
        ):
            with self.assertRaises(ValueError):
                check(*inputs)
