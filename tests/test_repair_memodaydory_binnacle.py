"""Hand checks only. No four-step enumeration when running these tests."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_binnacle as b


class BinnacleTests(unittest.TestCase):
    def test_display_and_true_answer(self):
        # For Y=00 and G=0, AB masses are 9,3,3,1. G=1 swaps the halves.
        self.assertEqual(
            [b.query(i, 0) for i in range(4)], [(10, 6), (6, 10), (9, 7), (3, 13)]
        )
        self.assertEqual(b.query(0, 3), (10, 6))
        self.assertEqual(b.query(2, 3), (1, 15))

    def test_filter_with_one_transition(self):
        # Only R moves, so starts 00 and 10 feed end 00 with weights 56 and 8.
        kernel = b.transition(1, 0)
        history = (0, 3)
        self.assertEqual(b.transition(0, 1)[0], (56, 8, 0, 0))
        self.assertEqual(b.transition(1, 1)[0], (49, 7, 7, 1))
        self.assertEqual(b.paths(history, kernel)[0], [504, 0, 216, 0])
        expected = (528, 720, 720, 528)
        self.assertEqual(b.forward(history, kernel), ((9, 1, 3, 3), expected))
        self.assertEqual(tuple(map(sum, zip(*b.paths(history, kernel)))), expected)
        self.assertEqual(b.forward(history, b.transition(0, 0))[-1], (576,) * 4)

    def test_replay_after_bit_change(self):
        history = (0, 3)
        kernel = b.transition(0, 1)
        original = b.forward(history, kernel)
        edited, trace = b.toggle(history, original, kernel, 0, 2)
        self.assertEqual(edited, (2, 3))
        self.assertEqual(trace, b.forward((2, 3), kernel))
        self.assertEqual(b.toggle(edited, trace, kernel, 0, 2), (history, original))
        self.assertEqual(
            b.toggle(history, original, kernel, 1, 1),
            ((0, 2), b.forward((0, 2), kernel)),
        )

    def test_weighted_scores_and_ties(self):
        score = b.metrics({"a": (3, 1), "b": (1, 3), "c": (1, 1)})
        self.assertEqual(score["hit"], "7/10")
        self.assertEqual(score["brier"], "1/5")
        self.assertEqual(score["predictOne"], "2/5")
        self.assertEqual(score["abstain"], "1/5")
        self.assertEqual(score["coverage"], "4/5")
        self.assertEqual(score["hitGivenDecision"], "3/4")
        self.assertIsNone(b.metrics({"a": (1, 1)})["hitGivenDecision"])

    def test_strict_split_excludes_ties(self):
        low = (Fraction(1, 4), "01", "10")
        tie = (Fraction(1, 2), "01", "01")
        high = (Fraction(3, 4), "10", "01")
        report = b.order_report({(0, 1, 1): [low, tie], (1, 1, 1): [low, high]})
        self.assertEqual(report["varyingPosterior"], 2)
        self.assertEqual(report["strictSplits"], 1)
        self.assertEqual(report["witness"]["Y"], "01")
        self.assertEqual(report["witness"]["strict"][1]["pOne"], "3/4")
