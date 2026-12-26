"""BRACE hand checks on horizons no longer than five requests."""

import unittest
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_brace as brace


class Brace(unittest.TestCase):
    def test_first_decision_precedes_reward(self):
        for start, hits in enumerate((48, 34)):
            observed = brace.scenario(1, start, None, 3, 3)["all"]
            self.assertEqual(observed["accuracy"], Fraction(hits, 64))
            self.assertEqual(observed["review"], 1)
            self.assertEqual(observed["net"], Fraction(hits, 64) - Fraction(1, 50))
        lost = brace.scenario(2, 0, 1, 3, None)["post"]
        # An equal A and Z on the first request gives a negative score.
        self.assertEqual(lost["noReviewProbability"], Fraction(8 + 8, 64))

    def test_against_four_step_enumeration(self):
        # Independent literal enumeration. The second half uses the other law.
        result = brace.scenario(4, 1, 2, 3, 2)
        all_hits = all_checks = post_hits = post_checks = missed = 0
        laws = ((15, 9, 25, 15),) * 2 + ((8, 16, 32, 8),) * 2
        for path in product(range(4), repeat=4):
            weight = 1
            for law, item in zip(laws, path, strict=True):
                weight *= law[item]
            evidence = 0
            last = -1
            for t, item in enumerate(path):
                query = evidence >= 0 or t - last == 2
                a = item // 2
                correct = (1 - a) if query and evidence >= 0 and item % 2 else a
                all_hits += weight * correct
                all_checks += weight * query
                if t >= 2:
                    post_hits += weight * correct
                    post_checks += weight * query
                if query:
                    last = t
                    evidence = max(-3, min(3, evidence + (-3, 2, 1, -3)[item]))
            missed += weight * (last < 2)
        for key, hits, checks, n in (
            ("all", all_hits, all_checks, 4),
            ("post", post_hits, post_checks, 2),
        ):
            self.assertEqual(result[key]["accuracy"], Fraction(hits, n * 64**4))
            self.assertEqual(result[key]["review"], Fraction(checks, n * 64**4))
        self.assertEqual(result["post"]["noReviewProbability"], Fraction(missed, 64**4))

    def test_controls_and_clipped_replay(self):
        self.assertEqual(
            brace.scenario(5, 0, 2, 3, 4, "periodic")["all"]["review"], Fraction(2, 5)
        )
        self.assertEqual(brace.scenario(5, 1, 2, 3, 1)["post"]["review"], 1)
        self.assertEqual(
            brace.scenario(5, 1, 2, 3, None, "never")["post"]["noReviewProbability"], 1
        )
        events = ((0, 0), (0, 0), (0, 1))
        corrected = ((0, 1), *events[1:])
        original = brace.replay(events, 4)
        updated = brace.replay(corrected, 4)
        self.assertEqual((original, updated), (-2, 1))
        self.assertNotEqual(original + 5, updated)
        self.assertEqual(brace.replay(events, 4), original)
        self.assertEqual(brace.replay(corrected, 4), updated)
        self.assertEqual(brace.replay(events, None) + 5, brace.replay(corrected, None))
