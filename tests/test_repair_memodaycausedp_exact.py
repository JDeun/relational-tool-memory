"""Compare the integer certificate with a separate conditional-probability DP."""

import unittest
from fractions import Fraction
from functools import cache

import numpy as np
from rtm_repair_memodaycausedp_exact import check
from rtm_repair_memodaytwincache_exact import _branches, _likelihood, best


def reference():
    policy = {}
    tied = set()

    @cache
    def solve(s):
        if sum(s) + sum(s[2:]) == 8:
            policy[s] = -1
            masses = _likelihood(s, False)
            accuracy = max(masses) / sum(masses)
            return accuracy, accuracy
        choices = {}
        for a in range(3):
            if a and not s[a - 1]:
                continue
            branches = _branches(s, a, False)
            choices[a] = tuple(
                sum(p * solve(after)[k] for p, after in branches) for k in range(2)
            )
        score = max(v[1] for v in choices.values())
        winners = [a for a, v in choices.items() if v[1] == score]
        policy[s] = min(winners)
        if len(winners) > 1:
            tied.add((s, max(winners)))
        return choices[best(s)[1]][0], score

    accuracy = solve((0,) * 5)
    return np.array(list(policy)), np.array(list(policy.values())), accuracy, tied


class Certificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states, cls.actions, cls.rates, cls.tied = reference()

    def test_full_policy(self):
        indices = np.random.default_rng(17).permutation(len(self.states))
        actual = check(self.states[indices], self.actions[indices])
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, (2, 2))
        # Shared replies have exactly the same law under either latent cause.
        for i, rate in enumerate(self.rates):
            self.assertIsInstance(rate, Fraction)
            self.assertEqual(actual[i, 0], float(rate))
            self.assertEqual(actual[i, 1], 0.5)
        self.assertGreaterEqual(actual[1, 0], actual[0, 0])

    def test_policy_coverage(self):
        for rows, acts in (
            (self.states[:-1], self.actions[:-1]),
            (
                np.vstack((self.states, self.states[-1])),
                np.append(self.actions, self.actions[-1]),
            ),
            (self.states.astype(float), self.actions),
            (self.states, self.actions[:, None]),
            (self.states, self.actions.astype(float)),
        ):
            with self.assertRaises(ValueError):
                check(rows, acts)
        corrupt = self.states.copy()
        corrupt[0] = [0, 0, 0, 0, 5]
        with self.assertRaises(ValueError):
            check(corrupt, self.actions)

    def test_terminal_and_root(self):
        for idx, action in ((np.flatnonzero(self.actions == -1)[0], 0), (-1, 1)):
            wrong = self.actions.copy()
            wrong[idx] = action
            with self.assertRaises(ValueError):
                check(self.states, wrong)

    def test_exact_tie(self):
        s, a = min(self.tied)
        wrong = self.actions.copy()
        row = np.flatnonzero((self.states == s).all(-1))[0]
        self.assertGreater(a, wrong[row])
        wrong[row] = a
        with self.assertRaises(ValueError):
            check(self.states, wrong)
