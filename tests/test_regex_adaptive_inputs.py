"""R5802. Independent finite-mixture, conditional write and audit choice tests."""

import unittest
from fractions import Fraction as F
from itertools import product
from math import sqrt

import numpy as np
import rtm_regex_adaptive as a

PAIRS = ((0, 0), (1, 0), (1, 1))


def _mixture(row):
    """Sequential urn likelihood in quarter units, including every possible reset."""
    joint = [F(0)] * 3
    for balls, cut in product((1, 4, 12), (0, 2, 5, 7, 10)):
        mass = F(1, 6) if cut == 0 else F(1, 24)
        urn = [balls] * 3
        for i, observed in enumerate(row):
            if i == cut:
                urn = [balls] * 3
            mass *= F(urn[observed], sum(urn))
            urn[observed] += 4
        for cause in range(3):
            joint[cause] += mass * F(urn[cause], sum(urn))
    return tuple(v / sum(joint) for v in joint)


def _updated(prior, action, reply):
    retained = [
        weight if action == 0 or bits[action - 1] == reply else F(0)
        for weight, bits in zip(prior, PAIRS, strict=True)
    ]
    return tuple(v / sum(retained) for v in retained)


def _expected(history, prior, action, reply):
    p = _updated(prior, action, reply)
    recent = list(map(int, history[-6:]))
    signs = [0, 0]
    if action:
        signs[action - 1] = 2 * int(reply) - 1
    freq = [F(recent.count(k), 6) for k in range(3)]
    relation = [2 * v - 1 for v in (*p, *freq, 1 - p[0], p[2])]
    state = [x - 1 for x in recent] + signs + relation
    return np.asarray(state, dtype=float), np.asarray(p, dtype=float)


def _decision(p):
    """Score an action separately for each truth using its observable answer."""
    risks = []
    p = tuple(F(v) for v in p)
    for action in range(3):
        risk = F(1, 25) if action else F(0)
        for weight, bits in zip(p, PAIRS, strict=True):
            if weight:
                reply = bits[action - 1] if action else None
                _, t, c = _updated(p, action, reply)
                risk += weight * ((t + c - bits[0]) ** 2 + (c - bits[1]) ** 2) / 2
        risks.append(risk)
    return next(i for i, v in enumerate(risks) if v <= min(risks) + F(1, 10**12))


class AdaptiveInputs(unittest.TestCase):
    def setUp(self):
        rows = [
            [0] * 12,
            [1] * 12,
            [2] * 12,
            [0, 1, 2] * 4,
            [0, 2, 0, 1, 1, 2, 2, 1, 0, 1, 0, 0],
            [2, 2, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0],
        ]
        rows.extend([0] * cut + [2] * (12 - cut) for cut in (2, 5, 7, 10))
        self.history = np.asarray(rows, dtype=np.uint8)
        self.priors = [_mixture(row) for row in rows]

    def test_all_fifteen_components(self):
        expected = np.asarray(self.priors, dtype=float)
        actual = a.prior(self.history)
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        # Reordering within a stratum leaves every candidate cut's counts unchanged.
        permuted = self.history[:, [1, 0, 4, 2, 3, 6, 5, 9, 7, 8, 11, 10]]
        np.testing.assert_allclose(a.prior(permuted), expected, rtol=0, atol=1e-12)
        rotated = (self.history + 1) % 3
        np.testing.assert_allclose(
            a.prior(rotated), expected[:, [2, 0, 1]], rtol=0, atol=1e-12
        )

    def test_no_check_and_scalar_or_mixed_replies(self):
        clean = self.history.copy()
        mixed = np.arange(len(clean), dtype=np.uint8) % 2
        for action, reply in [(0, None), *product((1, 2), (0, 1, mixed, 1 - mixed))]:
            with self.subTest(action=action, reply=reply):
                state, prob = a.encode(self.history, action, reply)
                self.assertEqual(state.shape, (len(clean), 16))
                self.assertEqual(prob.shape, (len(clean), 3))
                self.assertEqual(state.dtype.kind, "f")
                self.assertEqual(prob.dtype.kind, "f")
                for i, row in enumerate(clean):
                    bit = reply[i] if isinstance(reply, np.ndarray) else reply
                    x, p = _expected(row, self.priors[i], action, bit)
                    np.testing.assert_allclose(state[i], x, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(prob[i], p, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(self.history, clean)
        state, prob = a.encode(clean)
        np.testing.assert_array_equal(state[:, 6:8], 0)
        np.testing.assert_allclose(
            prob, np.asarray(self.priors, float), rtol=0, atol=1e-12
        )

    def test_tie_tolerance_and_direct_brier_risk(self):
        # With cause 2 excluded, the past check's gain is e*(1-e)/2 - 0.04.
        edge = (1 - sqrt(0.68)) / 2
        delta = (0.0, 1e-12, 4e-12)
        cases = [[edge + d, 1 - edge - d, 0] for d in delta]
        cases += [[0.25 - d, 0.5, 0.25 + d] for d in delta]
        cases += [
            [x / 16, (16 - x - z) / 16, z / 16]
            for x in range(17)
            for z in range(17 - x)
        ]
        expected = [_decision(row) for row in cases]
        self.assertEqual(expected[:6], [0, 0, 1, 1, 1, 2])
        actual = a.choose(np.asarray(cases, dtype=float))
        self.assertIn(actual.dtype.kind, "iu")
        np.testing.assert_array_equal(actual, expected)

    def test_invalid_history_action_or_reply(self):
        h = self.history
        invalid = h.copy()
        invalid[-1, 5] = 3
        for row in (invalid, h[:, :11], h[0]):
            with self.assertRaises(ValueError):
                a.prior(row)
        mixed = np.zeros(len(h), dtype=int)
        mixed[7] = 2
        for action, reply in (
            (0, 1),
            (1, None),
            (3, 0),
            (2, -1),
            (1, mixed),
            (2, mixed[:3]),
        ):
            with self.assertRaises(ValueError):
                a.encode(h, action, reply)
        for bad in ((1, 1, -1), (0.1, 0.2, 0.6), (np.nan, 0.3, 0.7)):
            with self.assertRaises(ValueError):
                a.choose(np.asarray([bad]))
