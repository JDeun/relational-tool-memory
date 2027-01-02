"""Synthetic checks of the R6111/12 pre-inspection memory gate."""

import unittest

import numpy as np
import torch
from rtm_repair_select_run import mask, matches, route


class RepairSelectRouteTest(unittest.TestCase):
    def test_thresholds_and_common_reversal(self):
        similarity = np.array(
            [
                [[0.799999, 0.1], [0.8, 0.6], [0.6, 0.8], [0.95, 0.850001]],
                [[0.84, 0.5], [0.25, 0.99], [1.0, 0.0], [0.0, 1.0]],
            ]
        )
        projection = np.array([[1, 0.1, -0.1, 0.9], [0.099999, -0.099999, -1, 0.0]])
        expected = np.array([[0, 2, 2, 0], [1, 1, 1, 1]], dtype=np.int8)
        for scores, sign in (
            (similarity, projection),
            (similarity[..., ::-1], -projection),
        ):
            actual = route(scores, sign)
            self.assertEqual(actual.dtype, np.dtype(np.int8))
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(
                route(scores, -sign), [[0, 1, 1, 0], [1, 1, 2, 1]]
            )

    def test_exact_tenth_gap_from_integer_character_counts(self):
        # Exactly one additional matching character out of ten clears the gate.
        old = np.array([["abcdefghij", "abcdefghix"], ["abcdefghix", "abcdefghxx"]])
        text = np.full((2, 2), "abcdefghij")
        similarity = matches(old, text)
        np.testing.assert_array_equal(similarity, [[[1.0, 0.9]] * 2, [[0.9, 0.8]] * 2])
        projection = np.array([[0.1, -0.1], [0.1, -0.1]])
        for scores, sign in (
            (similarity, projection),
            (similarity[..., ::-1], -projection),
        ):
            np.testing.assert_array_equal(route(scores, sign), [[2, 1], [2, 1]])

    def test_no_identification_even_with_strong_projection(self):
        old = np.array([["same", "same"], ["", ""], ["abcdefghix", "abcdefghiy"]])
        current = np.array([["same", "other"], ["", "same"], ["abcdefghij", ""]])
        projection = np.array([[1.0, -1.0]] * 3)
        mode = route(matches(old, current), projection)
        np.testing.assert_array_equal(mode, np.zeros_like(projection))
        signal = torch.ones((6, 2))
        torch.testing.assert_close(mask(signal, mode), torch.zeros_like(signal))

    def test_row_major_order_mask_channels_and_restore(self):
        mode = np.array([[2, 0, 1], [1, 2, 0]], dtype=np.int8)
        signal = torch.arange(1, 13, dtype=torch.float64).reshape(6, 2)
        before = signal.clone()
        expected = torch.tensor(
            [[1, 2], [0, 0], [5, 0], [7, 0], [9, 10], [0, 0]], dtype=signal.dtype
        )
        for multiplier in (1, -1, 1):
            torch.testing.assert_close(
                mask(multiplier * signal, mode), multiplier * expected
            )
        torch.testing.assert_close(signal, before)

    def test_invalid_scores(self):
        for score, projection in (
            ([0.9, 0.2, 0.1], 0.8),
            ([0.9, 0.2], np.nan),
            ([0.9, 0.2], -1.001),
            ([0.8, -0.1], 0.8),
            ([1.1, 0.2], 0.8),
            ([np.inf, 0.2], 0.8),
        ):
            with (
                self.subTest(score=score, projection=projection),
                self.assertRaises(ValueError),
            ):
                route(np.array([score]), np.array([projection]))
