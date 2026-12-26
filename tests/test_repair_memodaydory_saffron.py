"""Hand-built wiring, policy and rational score checks for SAFFRON."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import rtm_repair_memodaydory_saffron as s


class SaffronTest(unittest.TestCase):
    def test_roles_use_display_order_and_rest_skip_the_target(self):
        hw = s.mint.Wiring(
            True, 1, (2, 0, 1), (2, 0, 1), (1, -1, -1, 1, -1, 1, 1), 27, 13
        )
        fit = {
            "seed": 4,
            "roles": [2, 0, 1, 1, 2, 1, 0],
            "signs": [1, -1, -1, 1, -1, 1, 1],
            "port": 1,
            "cause": "forward",
        }
        self.assertEqual(s.truth(hw), {k: v for k, v in fit.items() if k != "seed"})
        fit["signs"][4] *= -1
        fit["cause"] = "common"
        with patch.object(s.mint, "wiring", return_value=hw):
            counts = s.recovery([fit])["correct"]
        self.assertEqual(
            counts,
            {
                "roles": 7,
                "all_roles": 1,
                "signs": 6,
                "all_signs": 0,
                "port": 1,
                "cause": 0,
                "all": 0,
            },
        )

    def test_exact_net_contrast_keeps_ties_separate(self):
        def policies(x):
            return {
                "pooled": {"adaptive": {"net": Fraction(x, 9)}},
                "blind": {"adaptive": {"net": Fraction(3, 9)}},
            }

        scores = {
            "aggregate": policies(4),
            "conditions": [
                {"device": i, "q": "1/3", "policies": policies(x)}
                for i, x in enumerate((7, 3, 2))
            ],
        }
        result = s.contrast(scores, "blind")
        self.assertEqual(result["pooled_minus_baseline"], Fraction(1, 9))
        self.assertEqual([result[k] for k in ("wins", "ties", "losses")], [1, 1, 1])
        self.assertEqual(
            result["counterexamples"],
            [{"device": 2, "q": "1/3", "pooled_minus_baseline": Fraction(-1, 9)}],
        )

    def test_even_unselected_answers_must_match(self):
        policies = {key: [[0, 1] + [0] * 13] for key in ("pooled", *s.LAYERS)}
        policies["layer4"][0][-1] = 2
        with self.assertRaisesRegex(AssertionError, "layer4"):
            s.evaluate([], [{"device": 1, "q": "2/3", "policies": policies}])

    def test_missing_conditions_fail_before_scoring(self):
        with self.assertRaises(ValueError):
            s.report([], [])
