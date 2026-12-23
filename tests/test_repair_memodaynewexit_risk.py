import unittest

import numpy as np
from rtm_repair_memodaynewexit_risk import risks


class TrustAudit(unittest.TestCase):
    def test_correct_report_can_be_wrong_answer(self):
        reports = np.tile([[0, 0], [1, 1], [0, 1], [1, 0]], (64, 1, 1))
        truth = {
            "truth": reports,
            "target": reports[:, :, 0],
            "source": np.zeros(64, dtype=int),
        }
        ep = {"choice": np.ones(64, dtype=int)}
        raw = {
            "pred": np.stack([reports[:, :, 1]] * 5),
            "early": np.ones((5, 64, 4), dtype=int),
        }
        result = risks(ep, raw, truth)
        self.assertEqual(result["correctSource"]["requests"], 0)
        self.assertEqual(result["wrongButSameAnswer"]["earlyCorrect"], 128)
        self.assertEqual(result["wrongAndConflicting"]["correctOnChosenText"], 128)
        self.assertEqual(result["wrongAndConflicting"]["earlyCorrect"], 0)
        raw["early"][3, 0, 0] = 0
        raw["pred"][3, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            risks(ep, raw, truth)
