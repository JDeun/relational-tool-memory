"""Synthetic order comparisons for two-sentence repair records."""

import unittest

import numpy as np
from rtm_repair_align_plan import orientation


class RepairAlignTest(unittest.TestCase):
    def setUp(self):
        self.cards = np.array(
            [
                [["가", "나"], ["나", "가"], ["가", "나"], ["나", "다"]],
                [["x", "y"], ["y", "x"], ["y", "x"], ["Y", "x"]],
                [["", "b"], ["a", ""], ["a", "b"], ["b", "a"]],
                [["a", "b"], ["z", "z"], ["b", "a"], ["a", "b"]],
            ],
            dtype=str,
        )
        self.selected = np.arange(4, dtype=np.int64)
        self.expected = np.array(
            [[1, -1, 1, 0], [-1, 1, 1, 0], [0, 0, 1, -1], [1, 0, -1, 1]],
            dtype=np.int8,
        )

    def test_exact_reversed_hidden_and_unmatched(self):
        before = self.cards.copy()
        got = orientation(self.cards, self.selected)
        self.assertEqual(got.dtype, np.dtype(np.int8))
        self.assertEqual(got.shape, (4, 4))
        np.testing.assert_array_equal(got, self.expected)
        np.testing.assert_array_equal(self.cards, before)

    def test_selected_empty_or_ambiguous_including_itself(self):
        cards = np.array(
            [
                [["", "y"], ["x", "y"], ["", "y"], ["y", ""]],
                [["x", ""], ["", "x"], ["x", "y"], ["x", ""]],
                [["x", "x"], ["x", "y"], ["x", "x"], ["y", "x"]],
                [["", ""], ["", ""], ["a", "a"], ["a", "b"]],
            ]
        )
        selected = np.array([0, 3, 2, 1], dtype=np.int32)
        result = orientation(cards, selected)
        np.testing.assert_array_equal(result, np.zeros((4, 4), dtype=np.int8))

    def test_common_reversal_and_different_batch_size(self):
        indices = [3, 0, 2, 1, 0, 1]
        cards = self.cards[indices]
        selected = self.selected[indices]
        for view in (cards, cards[..., ::-1]):
            np.testing.assert_array_equal(
                orientation(view, selected), self.expected[indices]
            )

    def test_changing_selected_copy_reverses_only_comparable_signs(self):
        got = orientation(self.cards[:1], np.array([1]))
        np.testing.assert_array_equal(got, -self.expected[:1])

    def test_invalid_index_and_shapes(self):
        for selected in (
            np.array([0, 1, -1, 3]),
            np.array([4, 1, 2, 3]),
            self.selected[:3],
            self.selected[:, None],
            np.array(0),
        ):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                orientation(self.cards, selected)
        for cards in (
            self.cards[:, :3],
            self.cards[:, :, :1],
            self.cards[:, :, 0],
            self.cards[..., None],
        ):
            with self.subTest(shape=cards.shape), self.assertRaises(ValueError):
                orientation(cards, self.selected)
