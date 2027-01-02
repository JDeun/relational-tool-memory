import unittest

import numpy as np
from rtm_repair_memodaydory_sprout_decompose import explain


class ScoreParts(unittest.TestCase):
    def test_identical_rows_have_only_the_constant_contribution(self):
        h = np.ones((8, 8, 1))
        y = np.tile(np.arange(8) < 2, (8, 1))
        y[4:] = ~y[4:]
        w = np.where(np.arange(8) < 4, 4.0, -4.0)[:, None] / 57.0
        scores = np.broadcast_to(w, y.shape)
        result = explain(h, y, w, scores)
        self.assertEqual(result["total"]["dominantAligned"], 64)
        with self.assertRaises(ArithmeticError):
            explain(h, y, w, -scores)
