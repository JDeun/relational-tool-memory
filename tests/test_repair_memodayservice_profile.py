import unittest

import numpy as np
from rtm_repair_memodayservice_profile import breakdown


class ProfileTest(unittest.TestCase):
    def test_partition(self):
        choice = np.zeros((4, 1, 2), dtype=int)
        choice[1, 0, 0] = 1
        pred = np.zeros((4, 1, 8), dtype=int)
        pred[1, 0, 0] = 1
        pred[2, 0, 4] = 1
        early = np.zeros_like(pred)
        early[1, 0, [0, 4]] = 1
        row = {
            "pred": pred,
            "prob": choice,
            "early": early,
            "wallMs": np.full((4, 1), 10.0),
            "routeMs": np.ones((4, 1)),
            "observeMs": np.full((4, 1), 2.0),
        }
        target = np.zeros((1, 8), dtype=int)
        result = breakdown(row, pred, choice, target)
        self.assertEqual(result["otherSourceNet"], -1)
        self.assertEqual(result["depthNetSameSource"], 1)
        self.assertEqual(result["net"], 0)
        self.assertEqual(result["setupPercent"], 30)
        self.assertAlmostEqual(result["noSetupGoodput"], 1000.0)
        pred[2, 0, -1] = 1
        with self.assertRaises(AssertionError):
            breakdown(row, pred, choice, target)
