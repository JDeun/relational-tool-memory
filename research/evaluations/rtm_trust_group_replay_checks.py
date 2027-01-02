"""R1456. Distinguish each recovery interval from the transition event."""

import unittest

import numpy as np
import rtm_trust_group_replay_score as score
import rtm_trust_group_score as earlier


class RecoveryTests(unittest.TestCase):
    def test_timing_and_residual(self):
        phase = np.array([[[0, 1, 3, 3, 3], [0, 2, 4, 4, 4]]])
        linked = np.array([[True, False]])
        y = np.ones_like(phase)
        half = np.full_like(phase, 0.5, dtype=float)
        p = half.copy()
        p[..., 2] = 1
        p[..., 3:] = 0
        z = {"force": y, "ignore": 1 - y, "posterior": half, "proposed": p}
        a = earlier.attribution(z, y, phase, linked)["proposed"]
        for key in ("rule", "channel"):
            first, full = a[key + "First"], a[key + "Return"]
            self.assertEqual(first["count"], 1)
            self.assertEqual(full["count"], 3)
            self.assertEqual(first["towardReference"] + first["residual"], 0.25)
            self.assertLess(full["towardReference"] + full["residual"], 0)
        self.assertEqual(a["ruleFirst"]["residual"], 0)
        self.assertNotEqual(a["channelFirst"]["residual"], 0)

    def test_ties_cannot_win(self):
        y = np.ones((8, 16, 64))
        flags = np.tile([True, False], (8, 8))
        phase = np.zeros(y.shape, int)
        for idx in (1, 2):
            phase[:, idx, 1:5] = idx
            phase[:, idx, 5:] = idx + 2
        keys = [
            "force",
            "ignore",
            "posterior",
            "query_write",
            "mean_trust",
            "group_tool",
            "group_trust",
        ]
        arms = {k: y.copy() for k in keys + [str(i) for i in range(40)]}
        result = score.evaluate(arms, y, phase, flags, score.trial.grade.draws())
        self.assertTrue(result["guard"])
        self.assertFalse(result["pass"])
        self.assertEqual(result["groupsVsOld"]["matched"]["gain"], 0)
