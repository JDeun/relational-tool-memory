import unittest

import numpy as np
from rtm_repair_memodaydory_overlap import compare


class Overlap(unittest.TestCase):
    def test_language_and_context(self):
        layout = np.arange(31, -1, -1).reshape(8, 4)
        y = np.tile([[False, True], [False, True], [True, True], [True, True]], (8, 1))
        scores = np.broadcast_to(np.where(y, 1.0, -1.0), (2, 32, 2)).copy()
        scores[0, 1, 0] = 1
        scores[1, 6, 1] = 0
        pred = scores[:, layout]
        good = y[layout]
        z = compare(pred, good, layout, 1)
        self.assertEqual(z["fixed"][0], [[0, 1], [0, 0]])
        self.assertEqual(z["lost"][0], [[0, 0], [1, 0]])
        self.assertEqual(z["netPerSituation"][0], [1, -1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(z["changed"], [2, 0])
        with self.assertRaises(ValueError):
            compare(pred, good, layout * 0, 1)
