import unittest

import numpy as np
from rtm_repair_memodayoverhead_score import boundary, summarize


class OverheadTest(unittest.TestCase):
    def test_roots(self):
        line = boundary(
            np.array([[2, 1], [1, 2], [1, 1], [2, 2]]),
            np.array([[192, 64], [64, 192], [1, 2], [1, 1]]),
        )
        np.testing.assert_array_equal(line["crossing"], [1, 1, -1, -1])
        np.testing.assert_array_equal(line["neverWins"], [False, False, False, True])

    def test_zero_difference_and_energy(self):
        h = np.full((5, 2, 2, 8), 20)
        wall = h.astype(float)
        e = np.ones_like(wall)
        e[[0, 2], :, 1] = -1
        draws = np.tile(np.arange(8), (4096, 1))

        def trial():
            return summarize(h, wall, e, draws, [0.0, 25.0, 100.0, 500.0])

        x = trial()
        np.testing.assert_array_equal(x["ci"][..., 0], x["estimate"])
        np.testing.assert_array_equal(x["estimate"][..., 1:], 0.0)
        self.assertTrue(x["expected"][[0, 2]].all())
        self.assertFalse(x["expected"][[1, 3, 4]].any())
        e[3, 0, 0, 1] = -1
        with self.assertRaises(ValueError):
            trial()
