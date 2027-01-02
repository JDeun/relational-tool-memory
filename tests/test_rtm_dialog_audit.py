import unittest

import numpy as np
from rtm_dialog_audit import verify_row


class DiagnosticBounds(unittest.TestCase):
    def test_adaptive_strictly_improves_over_any_fixed_continuation(self):
        # Each continuation splits only one of the two first-answer buckets.
        result = verify_row(
            np.array([0, 0, 1, 1]),
            np.array([[0, 1, 0, 0], [0, 0, 0, 1]]),
            np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
        )
        self.assertEqual(result["first"], [2, 2, 3, 4])
        self.assertEqual(result["second"], [2, 4, 4, 4])
        self.assertEqual(result["both"], [1, 2, 3, 4])
        self.assertEqual(result["identity"], [1, 2, 3, 4])

    def test_answers_can_be_certain_while_identity_is_not(self):
        result = verify_row([7, 7, 9], [[0, 0, 0]], [[3, 8], [3, 8], [4, 8]])
        self.assertEqual(result["identity"], [1, 2, 2, 2])
        self.assertEqual(result["both"], [2, 3, 3, 3])
        self.assertEqual(result["second"], [3, 3, 3, 3])

    def test_marginal_modes_are_not_a_joint_count(self):
        result = verify_row(
            [1] * 5,
            [[2] * 5, [3] * 5],
            [[0, 1], [0, 1], [0, 2], [1, 0], [2, 0]],
        )
        self.assertEqual(result["first"], [3] * 4)
        self.assertEqual(result["second"], [2] * 4)
        self.assertEqual(result["both"], [2] * 4)
        self.assertEqual(result["identity"], [1] * 4)

    def test_invalid_dimensions_and_labels(self):
        for args in (
            ([], [[]], []),
            ([[0]], [[0]], [[0, 1]]),
            ([0], np.empty((0, 1), dtype=int), [[0, 1]]),
            ([0], [[0, 1]], [[0, 1]]),
            ([0], [[0]], [[0]]),
            ([0], [[0]], [[0, 1], [2, 3]]),
            ([0.5], [[0]], [[0, 1]]),
            ([0], [[-1]], [[0, 1]]),
            ([0], [[0]], [[0, -1]]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                verify_row(*args)
