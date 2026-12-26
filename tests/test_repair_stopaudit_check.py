"""Exact finite-event references for R7197, using synthetic probabilities."""

import unittest
from fractions import Fraction as F
from itertools import product

import numpy as np
from rtm_repair_stopaudit_check import rebuild

_H = ((1, 1), (-1, -1), (-1, 1), (1, -1))
_SIGNS = (1, -1)


def _posterior(rows):
    """Return the best action and integrated label loss in the selected rows."""
    risk = F(0)
    edit = []
    for j in range(2):
        keep = sum(m for h, r, s, m in rows if h[j] < 0)
        flip = sum(m for h, r, s, m in rows if h[j] > 0)
        risk += min(keep, flip) / 2
        edit.append(1 if keep <= flip else -1)
    return tuple(edit), risk


def _policy(q, c, v, price):
    prior = [7 * q, q, 1 - q, 1 - q]
    rows = []
    for h, p in zip(_H, prior, strict=True):
        for first, second, copy in product(_SIGNS, _SIGNS, (False, True)):
            chance = (
                (c if copy else 1 - c)
                * F(4 if first == 1 else 1, 5)
                * F(4 if second == 1 else 1, 5)
            )
            r = h[v] * first
            s = h[1 - v] * (first if copy else second)
            rows.append((h, r, s, p * chance))
    denominator = sum(prior)
    keep = sum(p * h.count(-1) for h, p in zip(_H, prior, strict=True)) / 2
    audit = price * denominator
    plan = {}
    for r in _SIGNS:
        observed = [row for row in rows if row[1] == r]
        action, stop = _posterior(observed)
        buy = price * sum(row[-1] for row in observed)
        edits = {}
        for s in _SIGNS:
            edits[s], risk = _posterior([row for row in observed if row[2] == s])
            buy += risk
        audit += min(buy, stop)
        for s in _SIGNS:
            plan[r, s] = (2, edits[s]) if buy < stop else (1, action)
    if audit >= keep:
        return {pair: (0, (1, 1)) for pair in plan}
    return plan


class StopAuditCheck(unittest.TestCase):
    def setUp(self):
        self.q = np.tile(
            np.array([0, 0.25, 0.5, 0.875, 1, 0.125, 0.625, 0.75] * 2), (4, 1)
        )
        self.q[2:] = 1 - self.q[2:]
        self.c = np.linspace(0, 1, 17)

    def test_fraction_reference(self):
        calls, state = rebuild(self.q, self.c)
        for actual in calls, state:
            self.assertEqual(actual.shape, (17, 4, 2, 2, 2, 3, 16))
            self.assertEqual(actual.dtype, np.int8)
        for k, v, j in product((0, 5, 16), range(2), range(3)):
            for p in (F(0), F(1, 8), F(1, 2), F(7, 8), F(1)):
                ref = _policy(p, F(k, 16), v, F((0, 1, 4)[j], 100))
                for w, b, t in np.ndindex(4, 2, 2):
                    slots = self.q[w] == float(p)
                    r = _H[w][v] * (-1) ** b
                    s = _H[w][1 - v] * (-1) ** t
                    count, edit = ref[r, s]
                    expected = _H.index(tuple(edit[i] * _H[w][i] for i in (0, 1)))
                    np.testing.assert_array_equal(calls[k, w, v, b, t, j, slots], count)
                    np.testing.assert_array_equal(
                        state[k, w, v, b, t, j, slots], expected
                    )

    def test_cannot_consult_unobserved_outcomes(self):
        calls, state = rebuild(self.q, self.c)
        self.assertEqual(set(np.unique(calls)), {0, 1, 2})
        # Initial inspection is independent of either response. The second
        # inspection cannot depend on its own response, even on zero-mass paths.
        np.testing.assert_array_equal(calls[:, :, :, 0] > 0, calls[:, :, :, 1] > 0)
        np.testing.assert_array_equal(calls[..., 0, :, :], calls[..., 1, :, :])
        mask = calls[..., 0, :, :] < 2
        np.testing.assert_array_equal(
            state[..., 0, :, :][mask], state[..., 1, :, :][mask]
        )
        for w in range(4):
            np.testing.assert_array_equal(state[:, w][calls[:, w] == 0], w)

    def test_exact_root_boundary(self):
        # With shared errors and q near 7/9, both responses justify buying
        # again. The total reduction before costs is .6(1-q)/(2+6q).
        for improvement, expected in ((0, 0), (0.5e-12, 0), (2e-12, 2)):
            gain = 0.02 + improvement
            q = (0.6 - 2 * gain) / (0.6 + 6 * gain)
            calls, state = rebuild(np.full_like(self.q, q), np.ones(17))
            np.testing.assert_array_equal(calls[..., 1, :], expected)
            if expected == 0:
                for w in range(4):
                    np.testing.assert_array_equal(state[:, w, ..., 1, :], w)

    def test_saturation_and_invalid_inputs(self):
        calls, state = rebuild(np.ones_like(self.q), np.ones_like(self.c))
        np.testing.assert_array_equal(calls, 0)
        for w in range(4):
            np.testing.assert_array_equal(state[:, w], w)
        for q, c in (
            (self.q.T, self.c),
            (self.q, self.c[:-1]),
            (self.q, -self.c),
            (self.q + 0.01, self.c),
            (self.q, np.full(17, np.nan)),
        ):
            with self.assertRaises(ValueError):
                rebuild(q, c)
