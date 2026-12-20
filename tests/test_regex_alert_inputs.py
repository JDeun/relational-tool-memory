"""R5794. Independent checks of evidence, memory writes and experiment choice."""

import unittest
from fractions import Fraction as F
from itertools import product

import numpy as np
import rtm_regex_alert as a

OUTCOMES = ((0, 0), (1, 0), (1, 1))


def _ordered_probability(observed):
    """Integrate a sequence by drawing from a three-colour Pólya urn."""
    balls = [1, 1, 1]
    probability = F(1)
    for outcome in observed:
        probability *= F(balls[outcome], sum(balls))
        balls[outcome] += 1
    return probability


def _prior(history):
    seq = list(map(int, history))

    def evidence(s):
        steady = _ordered_probability(s)
        changed = _ordered_probability(s[:6]) * _ordered_probability(s[6:])
        return (steady + changed) / 2

    normalizer = evidence(seq)
    return tuple(evidence(seq + [j]) / normalizer for j in range(3))


def _condition(prob, action, reply):
    remaining = [
        p if action == 0 or pair[action - 1] == reply else F(0)
        for p, pair in zip(prob, OUTCOMES, strict=True)
    ]
    return tuple(p / sum(remaining) for p in remaining)


def _targets(prob):
    return tuple(
        sum(p * y for p, y in zip(prob, column, strict=True))
        for column in zip(*OUTCOMES, strict=True)
    )


def _cost(prob, action):
    """Enumerate each possible truth and use only its observed response."""
    cost = F(1, 25) if action else F(0)
    for mass, pair in zip(prob, OUTCOMES, strict=True):
        if mass:
            reply = pair[action - 1] if action else None
            forecast = _targets(_condition(prob, action, reply))
            cost += (
                mass
                * sum((p - y) ** 2 for p, y in zip(forecast, pair, strict=True))
                / 2
            )
    return cost


def _histories():
    return np.asarray(
        [
            [0] * 12,
            [1] * 12,
            [2] * 12,
            [0] * 6 + [2] * 6,
            [2] * 6 + [0] * 6,
            [0, 2] * 6,
            [0, 1, 2, 1, 1, 2, 1, 1, 0, 0, 0, 2],
        ],
        dtype=np.uint8,
    )


class AlertInputs(unittest.TestCase):
    def test_prior_is_evidence_weighted(self):
        history = _histories()
        expected = np.asarray([_prior(row) for row in history], dtype=float)
        actual = a.prior(history)
        self.assertEqual(actual.shape, (len(history), 3))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        # These rows have identical whole-history counts but different split evidence.
        self.assertGreater(actual[3, 2], actual[5, 2])
        self.assertLess(actual[4, 2], actual[5, 2])
        shuffled = history.reshape(-1, 2, 6)[:, :, ::-1].reshape(-1, 12)
        np.testing.assert_allclose(a.prior(shuffled), expected, rtol=0, atol=1e-12)

    def test_writes_use_only_the_selected_reply(self):
        history = _histories()
        snapshot = history.copy()
        priors = [_prior(row) for row in snapshot]
        for action, reply in [(0, None), *product((1, 2), (0, 1))]:
            with self.subTest(action=action, reply=reply):
                state, prob = a.encode(history, action, reply)
                self.assertEqual(state.shape, (len(history), 16))
                self.assertEqual(prob.shape, (len(history), 3))
                self.assertEqual(state.dtype.kind, "f")
                self.assertEqual(prob.dtype.kind, "f")
                signs = [0, 0]
                if action:
                    signs[action - 1] = 2 * reply - 1
                for i, prior in enumerate(priors):
                    p = _condition(prior, action, reply)
                    recent = list(map(int, snapshot[i, -6:]))
                    frequency = [F(recent.count(j), 6) for j in range(3)]
                    relation = [2 * x - 1 for x in (*p, *frequency, *_targets(p))]
                    expected = [v - 1 for v in recent] + signs + relation
                    np.testing.assert_allclose(
                        state[i], np.asarray(expected, dtype=float), rtol=0, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        prob[i], np.asarray(p, dtype=float), rtol=0, atol=1e-12
                    )
                np.testing.assert_array_equal(history, snapshot)
        for left, right in zip(
            a.encode(history), a.encode(history, 0, None), strict=True
        ):
            np.testing.assert_array_equal(left, right)

    def test_identifiability_and_response_correction(self):
        history = _histories()
        for action, unique_reply, cause in ((1, 0, 0), (2, 1, 2)):
            singleton = a.encode(history, action, unique_reply)
            _, ambiguous = a.encode(history, action, 1 - unique_reply)
            np.testing.assert_array_equal(singleton[1][:, cause], 1)
            np.testing.assert_array_equal(ambiguous[:, cause], 0)
            np.testing.assert_array_equal((ambiguous > 0).sum(axis=1), 2)
            corrected = a.encode(history, action, unique_reply)
            for left, right in zip(singleton, corrected, strict=True):
                np.testing.assert_array_equal(left, right)

    def test_choice_matches_exact_branch_costs(self):
        # Dyadic priors include near-certain histories and symmetric past/current ties.
        probabilities = [
            (F(x, 32), F(32 - x - z, 32), F(z, 32))
            for x in range(33)
            for z in range(33 - x)
        ]
        expected = [
            min(range(3), key=lambda action: _cost(p, action)) for p in probabilities
        ]
        self.assertEqual(set(expected), {0, 1, 2})
        actual = a.choose(np.asarray(probabilities, dtype=float))
        self.assertIn(actual.dtype.kind, "iu")
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual[probabilities.index((F(1, 4), F(1, 2), F(1, 4)))], 1)

    def test_invalid_history_or_observation(self):
        history = _histories()
        for action, reply in ((0, 0), (1, None), (2, 2), (3, 0)):
            with self.assertRaises(ValueError):
                a.encode(history, action, reply)
        with self.assertRaises(ValueError):
            a.prior(history[:, :-1])
        history[0, 0] = 3
        with self.assertRaises(ValueError):
            a.prior(history)
        for bad in ((1, -1, 1), (0.1, 0.2, 0.6), (np.nan, 0.2, 0.8)):
            with self.assertRaises(ValueError):
                a.choose(np.asarray([bad]))
