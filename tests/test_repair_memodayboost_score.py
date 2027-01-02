import unittest

import numpy as np
from rtm_repair_memodayboost_score import choices, evaluate, outcomes


class Action(unittest.TestCase):
    def test_strengths_and_rollback(self):
        grid = np.arange(-4, 5)[:, None, None]
        p = {
            "ticks": np.zeros((5, 2, 2, 2, 4, 32), np.uint8),
            "pred": np.broadcast_to(grid, (2, 8, 9, 16, 16)),
            "boost": np.broadcast_to(grid[::4], (2, 8, 3, 16, 16)),
        }
        p["ticks"][0] = 8
        p["ticks"][3] = 4
        truth = np.ones((2, 2, 32))
        labels = np.ones((16, 16, 2))
        result = evaluate(*outcomes(p, truth, labels))
        self.assertTrue(result["replicated"].all())
        self.assertFalse(result["improved"].any())
        self.assertTrue(result["restored"])
        np.testing.assert_array_equal(
            result["mean"][0, 0, [0, 1, 2, 8, 10]], [512, 512, 0, 0, 0]
        )
        p["ticks"][0, ..., 2, 0] = 0
        self.assertFalse(outcomes(p, truth, labels)[-1])
        p["ticks"][0, ..., 2, 0] = 3
        with self.assertRaises(ValueError):
            choices(p["ticks"])
