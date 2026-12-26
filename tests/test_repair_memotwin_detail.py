import unittest

import numpy as np
from rtm_repair_memotwin_detail import best_segments


class TestMixture(unittest.TestCase):
    def test_wins_in_middle(self):
        scores = np.array([[9, 10, 7, 14], [9, 7, 10, 14]])
        self.assertEqual(
            best_segments(scores),
            [[0, 1 / 3, [1]], [1 / 3, 2 / 3, [0]], [2 / 3, 1, [2]]],
        )

    def test_ties(self):
        scores = np.array([[4, 4, 3, 2], [3, 3, 2, 1]])
        self.assertEqual(best_segments(scores), [[0, 1, [0, 1]]])
