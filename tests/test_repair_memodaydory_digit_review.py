import unittest

import numpy as np
from rtm_repair_memodaydory_digit_review import restore


class Review(unittest.TestCase):
    def test_roundtrip(self):
        h = np.array([[[1.0, -0.0, 2.0], [0.0, 1.0, 2.0]]], np.float32)
        d = np.zeros_like(h)
        d[0, 0, 0] = 2**30
        saved = h.copy()
        r = restore(h, d)
        self.assertEqual((r["components"], r["rows"], r["pairs"]), (2, 1, 1))
        self.assertEqual(r["maxError"], 1.0)
        self.assertEqual(r["savedBytes"], 9)
        self.assertTrue(r["restored"] and r["reapplied"])
        self.assertEqual(h.tobytes(), saved.tobytes())

    def test_shape_and_nan(self):
        for v in (
            np.zeros((2, 3, 4), np.float32),
            np.zeros((2, 4, 4), np.float64),
            np.full((2, 4, 4), np.nan, np.float32),
        ):
            with self.assertRaises(ValueError):
                restore(v, v)
