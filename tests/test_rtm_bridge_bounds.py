"""Standalone tests for exact bridge diagnostics, without model imports."""

import unittest
from itertools import product
from pathlib import Path
from runpy import run_path

module = (
    Path(__file__).resolve().parents[1] / "research/evaluations/rtm_bridge_bounds.py"
)
bounds = run_path(str(module))["bounds"]


def question(lower, upper):
    """Create a two-token question whose feasible bias is (lower, upper)."""
    return [[upper, 0.0, -10.0], [lower, 0.0, -10.0]]


class BridgeBoundsTest(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(
            bounds([]), {"raw": 0, "common": 0, "individual": 0, "directional": 0}
        )
        with self.assertRaises(ValueError):
            bounds([[]])

    def test_shared_bias_and_touching_endpoints(self):
        cases = [
            [question(-2, 0)],
            [question(0, 2)],
            [question(0, 2)],
            [question(-1, 1)],
            [question(1, 1)],
            [question(2, -2)],
        ]
        self.assertEqual(
            bounds(cases), {"raw": 1, "common": 3, "individual": 4, "directional": 4}
        )

    def test_bias_is_shared_by_all_questions_in_a_case(self):
        cases = [
            [question(-2, 0), question(0, 2)],
            [question(-2, 1), question(0, 2)],
            [question(-1, 1), question(2, 1)],
        ]
        self.assertEqual(
            bounds(cases), {"raw": 0, "common": 1, "individual": 1, "directional": 2}
        )

    def test_other_tokens_can_block_a_directional_pair(self):
        cases = [
            [[[2, 0, 2], [0, 2, 2]]],
            [[[2, 0, 3], [0, 2, 0]]],
            [[[2, 0, 0], [0, 2, 2]]],
        ]
        self.assertEqual(
            bounds(cases), {"raw": 3, "common": 3, "individual": 3, "directional": 3}
        )
        self.assertEqual(
            bounds(cases, full=True),
            {"raw": 0, "common": 1, "individual": 1, "directional": 3},
        )

    def test_interval_narrower_than_float_spacing(self):
        # The open interval (1, 1 + 2**-55) contains no binary64 number.
        cases = [[[[1.0, -(2.0**-55), -4.0], [1.0, 0.0, -4.0]]]]
        self.assertEqual(
            bounds(cases, full=True),
            {"raw": 0, "common": 1, "individual": 1, "directional": 1},
        )

    def test_against_direct_scoring_on_small_integer_logits(self):
        def wins(pair, b, full):
            (a, c, x), (d, e, y) = pair
            return (
                a - b / 2 > c + b / 2
                and e + b / 2 > d - b / 2
                and (not full or (a - b / 2 > x and e + b / 2 > y))
            )

        worlds = list(product((-1, 0, 1), repeat=3))
        pairs = list(product(worlds, repeat=2))
        cases = [[pair] for pair in pairs]
        # Every possible boundary is an integer in [-4, 4]. Include midpoints.
        biases = [step / 2 for step in range(-8, 9)]
        for full in (False, True):
            scores = [[wins(pair, b, full) for b in biases] for pair in pairs]
            self.assertEqual(
                bounds(cases, full=full),
                {
                    "raw": sum(row[biases.index(0)] for row in scores),
                    "common": max(sum(column) for column in zip(*scores)),
                    "individual": sum(any(row) for row in scores),
                    "directional": sum(e - d > c - a for (a, c, _), (d, e, _) in pairs),
                },
            )


if __name__ == "__main__":
    unittest.main()
