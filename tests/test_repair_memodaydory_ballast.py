"""Handwritten small BALLAST alternatives only. No registered laws or panels."""

import unittest
from fractions import Fraction as F
from functools import cache
from itertools import product

import rtm_repair_memodaydory_ballast as ballast

_MIRROR = ((30, 2, 2, 30), (2, 30, 30, 2))
_FLAT = ((10, 10, 22, 22), (12, 8, 20, 24))
_ASYMMETRIC = ((4, 24, 28, 8), (15, 13, 15, 21))


def _exhaustive(laws, horizon):
    """Try all six actions at each node, allowing delayed exploration."""

    @cache
    def search(h, p):
        if h == 0:
            return F(0)
        mass = [(p * a + (1 - p) * b) / 64 for a, b in zip(*laws, strict=True)]
        # Unchecked feedback A has the same probability under either law.
        choices = [sum(mass[i : i + 2]) + search(h - 1, p) for i in (0, 2)]
        future = sum(
            w * search(h - 1, p * laws[0][i] / (64 * w)) for i, w in enumerate(mass)
        )
        for keep0, keep1 in product((0, 1), repeat=2):
            choices.append(mass[2 * keep0] + mass[1 + 2 * keep1] - F(1, 50) + future)
        return max(choices)

    return search(horizon, F(1, 2)) / horizon


class Ballast(unittest.TestCase):
    def test_option_to_delay(self):
        for laws in (_MIRROR, _FLAT, _ASYMMETRIC):
            for h in (1, 2, 3, 4):
                scores = ballast.evaluate(laws, h)
                self.assertEqual(
                    scores["policies"]["optimal"]["mean"]["utility"],
                    _exhaustive(laws, h),
                )

    def test_stop_and_prefix_tie(self):
        result = ballast.evaluate(_FLAT, 3)
        self.assertEqual(result["bestN"], 0)
        self.assertEqual(result["earlyStopProbability"], 1)
        self.assertEqual(
            result["policies"]["optimal"]["mean"],
            {"accuracy": F(11, 16), "calls": 0, "utility": F(11, 16)},
        )
        check = ballast.stress(_FLAT, 4)
        self.assertEqual(check["unannounced"]["optimal"]["noRequests"], 1)
        self.assertEqual(check["unannounced"]["always"]["noRequests"], 0)

    def test_greedy_vs_information(self):
        result = ballast.evaluate(_MIRROR, 2)
        policies = result["policies"]
        self.assertEqual(result["bestN"], 1)
        self.assertEqual(policies["myopic"]["mean"]["calls"], 0)
        self.assertEqual(policies["optimal"]["mean"]["calls"], 1)
        self.assertEqual(policies["oracle"]["mean"]["accuracy"], F(15, 16))
        correct = F(15, 16) ** 2 + F(1, 16) ** 2
        self.assertEqual(
            policies["optimal"]["mean"]["accuracy"], (F(1, 2) + correct) / 2
        )
        # At the initial posterior the tied Z branches must both keep.
        self.assertEqual(
            policies["optimal"]["byEnvironment"][0],
            policies["optimal"]["byEnvironment"][1],
        )
        switched = ballast.stress(_MIRROR, 2)
        carried = switched["unannounced"]["optimal"]
        restart = switched["boundaryReset"]["optimal"]
        self.assertEqual(carried["mean"]["accuracy"], 1 - correct)
        self.assertEqual(carried["noRequests"], 0)
        self.assertEqual(restart["mean"]["accuracy"], F(1, 2))
        self.assertEqual(restart["noRequests"], 1)

    def test_all_prefix_lengths_against_forward_paths(self):
        laws = _ASYMMETRIC
        h = 4
        _, best_n, ask, greedy = ballast._solve(laws, h)
        values = [
            ballast._forward(laws, h, ask, greedy, "prefix", n)[0]["mean"]["utility"]
            for n in range(h + 1)
        ]
        self.assertEqual(best_n, values.index(max(values)))

    def test_bad_laws(self):
        for law in ((12, 7, 21, 24), (10, 10, 21, 22), (33, 1, 15, 15)):
            with self.assertRaises(ValueError):
                ballast.evaluate((_FLAT[0], law), 2)
        with self.assertRaises(ValueError):
            ballast.stress(_MIRROR, 3)
