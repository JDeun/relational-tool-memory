"""TACKLE hand checks, independent of the full simplex sweep."""

import unittest

from rtm_repair_memodaydory_tackle import (
    cost,
    direct,
    errors,
    majority_errors,
    proposed_errors,
    weights,
)


class TackleTest(unittest.TestCase):
    def test_and_code_and_inversion(self):
        # On code zero predict (0,0,1,0); on one predict (1,1,0,1).
        encoder = (0, 0, 0, 1)
        decoder = (0, 1, 0, 1, 1, 0, 0, 1)
        self.assertEqual(errors(encoder, decoder), (1, 1, 1, 0))
        self.assertEqual(majority_errors(encoder), (1, 1, 1, 0))
        self.assertEqual(majority_errors((1, 1, 1, 0)), (1, 1, 1, 0))

    def test_constant_and_balanced(self):
        self.assertEqual(majority_errors((0, 0, 0, 0)), (2, 2, 2, 1))
        self.assertEqual(majority_errors((0, 0, 1, 1)), (0, 2, 2, 1))

    def test_concentrated_and_mixed(self):
        self.assertEqual(proposed_errors((0, 0, 0, 16)), 0)
        self.assertEqual(proposed_errors((0, 16, 0, 0)), 0)
        self.assertEqual(proposed_errors((4, 4, 4, 4)), 12)
        self.assertEqual(proposed_errors((10, 2, 1, 3)), 9)
        self.assertEqual(cost((10, 2, 1, 3), (0, 2, 2, 1)), 9)

    def test_small_simplex(self):
        self.assertEqual(
            list(weights(1)), [(0, 0, 0, 1), (0, 0, 1, 0), (0, 1, 0, 0), (1, 0, 0, 0)]
        )

    def test_two_active_inputs(self):
        self.assertEqual(direct(1, 1, 2), 0)
        self.assertEqual(direct(1, 1, 3), 1)
