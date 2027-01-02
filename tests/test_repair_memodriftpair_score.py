import unittest

import numpy as np
from rtm_repair_memodriftpair_score import evaluate


class Opposite(unittest.TestCase):
    def test_fixed_heuristic(self):
        target = np.tile([[6, 6], [6, 7], [7, 6], [7, 7]], (32, 1, 1))
        pred = np.broadcast_to(target[None, :, :, :, None], (2, 32, 4, 2, 19)).copy()
        pred[..., 1, 8] = 13 - pred[..., 0, 8]
        z = evaluate(target, pred, np.ones(2, bool))
        np.testing.assert_array_equal(z["counts"][:, 8], 0)
        np.testing.assert_array_equal(z["accuracy"][:, 0, 8], 0.5)
        self.assertFalse(z["internal"].any())
