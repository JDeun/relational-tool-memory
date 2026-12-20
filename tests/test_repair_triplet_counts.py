"""Synthetic occurrence counts, validation and transfer to longer histories."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_triplet_counts as counts


class TestRepairTripletCounts(unittest.TestCase):
    def setUp(self):
        self.keys = np.array([[5, 5, 5, 9], [5, 5, 9, 9], [5, 5, 5, 9], [12] * 4])
        self.bins = np.array([[1, 1, 2, 2], [1, 2, 2, 2], [1, 1, 2, 2], [3] * 4])
        self.y = np.array([1, -1, 1, -1])

    def test_per_occurrence_counts_and_per_row_loss(self):
        fitted = counts.fit(self.keys, self.bins, self.y, split=2)
        self.assertEqual(set(fitted), {"keys", "tables", "validation", "selected"})
        self.assertTrue(all(isinstance(val, np.ndarray) for val in fitted.values()))
        self.assertEqual(fitted["selected"].shape, ())
        self.assertEqual(fitted["selected"], 5)
        np.testing.assert_array_equal(fitted["keys"], [5, 9])
        table = np.full((2, 16), 0.5)
        table[0, 1] = 3 / 5
        table[1, 2] = 2 / 5
        np.testing.assert_array_equal(fitted["tables"], table)
        loss = [(1 - 17 / 30) ** 2, (1 - 2 / 5) ** 2]
        np.testing.assert_allclose(fitted["validation"], [(x + 0.25) / 2 for x in loss])
        pred = counts.predict(self.keys, self.bins, fitted)
        np.testing.assert_allclose(pred, [17 / 30, 0.55, 17 / 30, 0.5])

    def test_validation_can_change_choice_but_never_training_tables(self):
        original = counts.fit(self.keys, self.bins, self.y, 2)
        self.y[2] = -1
        changed = counts.fit(self.keys, self.bins, self.y, 2)
        self.assertEqual(changed["selected"], 9)
        np.testing.assert_array_equal(changed["tables"], original["tables"])

    def test_exact_tie_and_full_bit_range(self):
        keys = np.tile(np.array([4095] * 3 + [0] * 3, dtype=np.uint16), (6, 1))
        signs = np.array(
            [[0, 0, 15], [1, 15, 1], [0, 0, 1], [0, 0, 15], [0, 1, 15], [1, 1, 0]]
        )
        bins = np.column_stack([signs, signs[:, ::-1]]).astype(np.uint8)
        fitted = counts.fit(keys, bins, [1, -1, 1, 1, 1, -1], 4)
        self.assertEqual(fitted["selected"], 0)
        self.assertEqual(fitted["validation"][0], fitted["validation"][1])
        p0, p1, p15 = Fraction(7, 8), Fraction(2, 5), Fraction(3, 5)
        loss = ((1 - (p0 + p1 + p15) / 3) ** 2 + ((p1 + p1 + p0) / 3) ** 2) / 2
        self.assertEqual(fitted["validation"][0], float(loss))

    def test_transfer_and_missing_signature(self):
        fitted = counts.fit(self.keys, self.bins, self.y, split=2)
        for width in (120, 504):
            keys = np.full((3, width), 9, dtype=np.uint16)
            bins = np.ones_like(keys, dtype=np.uint8)
            keys[0, -2:] = 5
            keys[1] = 5
            bins[1, : width // 2] = 15
            np.testing.assert_allclose(
                counts.predict(keys, bins, fitted), [0.6, 0.55, 0.5]
            )

    def test_invalid_inputs(self):
        for keys, bins, y, split in (
            (self.keys, self.bins, self.y, 0),
            (self.keys, self.bins, self.y, 4),
            (self.keys + 4096, self.bins, self.y, 2),
            (self.keys, self.bins - 16, self.y, 2),
            (self.keys, self.bins, [1, 0, -1, 1], 2),
            (self.keys, self.bins[:, :2], self.y, 2),
        ):
            with self.assertRaises(ValueError):
                counts.fit(keys, bins, y, split)
