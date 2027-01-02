"""Hand-scripted device draws for CLOVE."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import rtm_repair_memodaydory_clove as clove


class CloveTest(unittest.TestCase):
    def test_independent_draws_and_separate_columns(self):
        h = [-1, 1, -1, 1, 1]
        z = [1, -1, 1, 1, -1, -1]
        with (
            patch.object(clove, "Random") as random,
            patch.object(clove.mint, "wiring", return_value="fixture"),
            patch.object(clove.mint, "trial", return_value=h + z) as trial,
        ):
            rng = random.return_value
            rng.choice.side_effect = [-1, 1, 1, -1]
            rng.randrange.side_effect = [2, 3]
            block = clove.draw(77, Fraction(3, 8), size=2)
        random.assert_called_once_with("clove/1764101/77/3/8")
        self.assertEqual([c.args for c in rng.randrange.call_args_list], [(8,), (8,)])
        self.assertEqual(
            [c.args for c in trial.call_args_list],
            [(rng, "fixture", -1, 1, 1), (rng, "fixture", 1, -1, -1)],
        )
        self.assertEqual(block["histories"], [h, h])
        self.assertEqual(block["replies"], [z, z])
        self.assertEqual(block["answers"], [1, 2])
