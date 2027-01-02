import unittest

import numpy as np
import rtm_regex_interventions as r


class TestAnonymous(unittest.TestCase):
    def test_unknown_count_and_renumbering(self):
        rows = np.array([[0, 1], [0, 0], [1, 0], [0, 0], [1, 0]])
        table, index = r.discover(rows)
        self.assertEqual(len(table), 3)
        np.testing.assert_array_equal(table[index], rows)
        np.testing.assert_array_equal(r.discover(rows[::-1])[0], table)

    def test_ambiguous_and_inconsistent(self):
        table = np.array([[0, 0], [0, 1], [1, 1]])
        np.testing.assert_allclose(r.update(table, (2, 3, 5), {0: 0}), [0.4, 0.6, 0])
        with self.assertRaises(ValueError):
            r.update(table, (2, 3, 5), {0: 1, 1: 0})

    def test_damage_and_restoration(self):
        with np.load(r.DEST.with_suffix(".npz")) as saved:
            active = (saved["queries"] >= 0).any(-1)
            np.testing.assert_array_equal(
                saved["posterior"], saved["restoredPosterior"]
            )
            np.testing.assert_array_equal(saved["forecast"], saved["corrected"])
            np.testing.assert_array_equal(
                (saved["corrupted"] != saved["forecast"]).any(-1), active
            )
            np.testing.assert_array_equal(saved["signatures"][:, :4], saved["old"])
            np.testing.assert_array_equal(
                saved["modes"][saved["labels"]], saved["fixtures"]
            )
