import unittest

import numpy as np
import rtm_repair_unique_data as src
from rtm_repair_unique_inputs import inputs
from rtm_repair_unique_text import TEMPLATES


class Unique(unittest.TestCase):
    def test_balance(self):
        idx, p, x = src.panel(inputs(), TEMPLATES)
        self.assertEqual(len(set(x[:, 0])), 256)
        self.assertEqual(len(set(p.flat)), 512)
        for block in idx.reshape(4, 8, 8, 4):
            for g, rows in enumerate(block):
                self.assertTrue((rows[:, 0] == g).all())
                np.testing.assert_array_equal(
                    np.bincount(2 * rows[:, 1] + rows[:, 2]), [2] * 4
                )
        for g, lang in np.ndindex(8, 2):
            rows = idx[(idx[:, 0] == g) & (idx[:, 1] == lang)]
            np.testing.assert_array_equal(np.bincount(rows[:, 3]), [2] * 8)

    def test_missing(self):
        with self.assertRaises(ValueError):
            src.panel(inputs()[:, :31], TEMPLATES)

    def test_collision(self):
        x = inputs()
        x[0, 0] = "[1,2,3]"
        with self.assertRaisesRegex(ValueError, "Uninformative"):
            src.panel(x, TEMPLATES)

    def test_histories(self):
        _, d = src.report()
        self.assertEqual(d["general"].shape, (24,))
        self.assertEqual(d["character"].shape, (4, 256))
        np.testing.assert_allclose(d["character"][0], -d["character"][1], atol=1e-12)
        self.assertEqual(d["beta"].shape, (2, 8, 3, 7))
