import unittest
from fractions import Fraction
from unittest.mock import patch

import rtm_repair_memodaydory_hazelnut as hazelnut


class HazelnutTests(unittest.TestCase):
    def test_exact_rank_with_late_and_small_pivots(self):
        rows = [(0, 2, 3), (2, 0, 3), (1, 1, 3), (0, 0, 0)]
        self.assertEqual(hazelnut.rank(rows), 2)
        self.assertEqual(hazelnut.rank([*rows, (0, 0, Fraction(1, 10**30))]), 3)

    def test_repeated_setting_can_increase_dimension(self):
        bias = hazelnut.ranks([(1, 1, 1, 1)])
        self.assertEqual(bias, {"constant": 1, "one_response": 2, "two_responses": 2})
        role_and_bias = hazelnut.ranks([(-1, 1, 1, 1)])
        self.assertEqual(role_and_bias["one_response"], 2)
        self.assertEqual(role_and_bias["two_responses"], 3)

    def test_moments_include_joint_wire_probabilities(self):
        # One part (0,1,1), three parts (1,0,0).
        self.assertEqual(
            hazelnut.moments((0, 0, 0, 1, 3, 0, 0, 0)),
            {"q": Fraction(3, 4), "b": Fraction(1, 4), "c0": Fraction(1, 4), "c1": 0},
        )

    def test_conditional_predictions_from_the_same_positive_observation(self):
        controls = ((1, 1, 1, 1), (-1, 1, 1, 1))
        with patch.object(hazelnut.a, "CONTROL", controls):
            example = hazelnut.counterexample()
        left, right = example["cases"]
        self.assertEqual(left["first_positive"], "7/8")
        self.assertEqual(right["first_positive"], "7/8")
        self.assertEqual(left["next_positive"], "61/112")
        self.assertEqual(right["next_positive"], "233/448")
        self.assertEqual(example["gap"], "11/448")
