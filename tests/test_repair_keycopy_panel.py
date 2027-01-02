"""Synthetic event assignment and object-to-action checks for R7399."""

import unittest

import numpy as np
from rtm_repair_keycopy_items import ITEMS
from rtm_repair_keycopy_panel import panel
from rtm_repair_keyuse_items import ITEMS as PREVIOUS
from rtm_repair_keyuse_panel import _format


class KeyCopyPanel(unittest.TestCase):
    def setUp(self):
        routes = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        self.index = np.random.default_rng(7399).permutation(routes)

    def test_route_and_permutation(self):
        original = self.index.copy()
        data = panel(self.index)
        self.assertEqual(set(data), {"route", "objects", "suffix", "language"})
        route = data["route"]
        self.assertEqual(route.shape, (320, 5))
        self.assertIn(route.dtype.kind, "iu")
        np.testing.assert_array_equal(data["language"], route[:, 1])
        np.testing.assert_array_equal(route[:, :4], list(np.ndindex(40, 2, 2, 2)))
        np.testing.assert_array_equal(route[:64, 4], -1)
        test = route[64:]
        np.testing.assert_array_equal(test[::2, 4], test[1::2, 4])
        np.testing.assert_array_equal(np.sort(test[::2, 4]), np.arange(128))
        np.testing.assert_array_equal(test[:, 1], self.index[test[:, 4], 1])
        rng = np.random.default_rng(739901)
        for lang in (0, 1):
            expected = rng.permutation(np.flatnonzero(self.index[:, 1] == lang))
            assigned = test[(test[:, 1] == lang) & (test[:, 3] == 0), 4]
            np.testing.assert_array_equal(assigned, expected)
        np.testing.assert_array_equal(self.index, original)

    def test_names_and_actions_in_both_orders(self):
        data = panel(self.index)
        self.assertEqual(data["objects"].shape, (320, 2))
        self.assertEqual(data["suffix"].shape, (320,))
        self.assertEqual(data["objects"].dtype.kind, "U")
        self.assertEqual(data["suffix"].dtype.kind, "U")
        np.testing.assert_array_equal(data["objects"][::2], data["objects"][1::2])
        for objects, suffix, route in zip(
            data["objects"], data["suffix"], data["route"], strict=True
        ):
            item, lang, swap_items, swap_actions, _ = route
            entry = ITEMS[item][lang]
            lines = suffix.split("\n")
            self.assertEqual(len(lines), 5)
            self.assertEqual(lines[0], "")
            self.assertEqual(
                lines[-1], "답 (A 또는 B):" if lang else "Answer (A or B):"
            )
            for key in (0, 1):
                name = key ^ swap_items
                answer = name ^ swap_actions
                self.assertEqual(objects[key], entry[name])
                label = "AB"[answer]
                verb = "" if lang else "To "
                self.assertEqual(lines[2 + answer], f"{label}. {verb}{entry[2 + name]}")
            actions = (entry[2 + swap_actions], entry[3 - swap_actions])
            self.assertEqual(suffix, _format(lang, objects, actions)[1])

    def test_only_calibration_pairs_reused(self):
        np.testing.assert_array_equal(ITEMS[:8], PREVIOUS[:8])
        previous = {tuple(pair[lang][:2]) for pair in PREVIOUS for lang in (0, 1)}
        for pair in ITEMS[8:]:
            for row in pair:
                self.assertNotIn(tuple(row[:2]), previous)
                self.assertNotIn(tuple(row[1::-1]), previous)

    def test_operation_ids_do_not_assign_tickets(self):
        original = panel(self.index)
        different = self.index.copy()
        different[:, 0] = 7 - different[:, 0]
        second = panel(different)
        for key in original:
            np.testing.assert_array_equal(original[key], second[key])

    def test_invalid_input_or_answer_column(self):
        for invalid in (
            np.column_stack((self.index, np.zeros(128, dtype=int))),
            self.index[:-1],
            self.index.astype(float),
            np.zeros_like(self.index),
            self.index + [0, 1],
            self.index + [1, 0],
        ):
            with self.assertRaises(ValueError):
                panel(invalid)
