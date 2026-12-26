"""Gate alignment, ties, controls and decision thresholds for R6648-51."""

import unittest

import numpy as np
import rtm_repair_guard_decision as decision
import rtm_repair_guard_score as score


class GuardScoreTest(unittest.TestCase):
    def test_role_specific_masks(self):
        # 720 chronological decisions so the historical reward normalizer applies.
        ids = np.tile(np.arange(48), 15).reshape(1, 1, 1, -1)
        edge = np.ones_like(ids, float)
        use = np.zeros((2, 8, 120), bool)
        use[:, 6] = True
        use[:, 0, :12] = True
        use[:, 0, 48:72] = True
        v = -np.ones((2, 2, 2, 39, *ids.shape), np.int8)
        v[:, :, :, 1] = 1
        v[:, :, 1, 35] = 0
        null = np.ones((2, 2, 2, 48), np.int8)
        y = score.score(v, null, use, ids, edge, np.zeros(48, int))
        np.testing.assert_allclose(y["path"][:, :, 0, 35], 0.61375 + 0.21375 * 0.5)
        np.testing.assert_allclose(y["path"][:, :, 1, 35], 0.4)
        np.testing.assert_allclose(y["path"][:, :, 2, 35], 0.8275)
        np.testing.assert_allclose(y["loss"][:, :, 0, 35], 0.5)
        np.testing.assert_allclose(y["loss"][:, :, 1, 35], 1.0)
        np.testing.assert_allclose(y["loss"][:, :, 2, 35], 0.0)
        np.testing.assert_allclose(y["empty"][:, :, :, 1], 0.0)

    def test_screen_joint_and_new_control(self):
        r = np.full((2, 2, 3, 39, 4, 2, 16), 0.50)
        y = np.zeros_like(r)
        r[:, :, :, 35] = 0.55
        r[:, :, :, 0] = 0.551
        y[:, :, :, 0] = 0.06
        y[:, :, :, 35] = 0.01
        r[0, 0, 0, 37, 0, 0] = 0.56
        a = score.compare(r, y)
        np.testing.assert_allclose(a["lead"][0, 0, 0, 0, 0], [0.05, -0.01, 0.05])
        a["ordinary"] = np.zeros((2, 2, 2, 3, 24, 5), bool)
        ok = {"passed": np.ones(2, bool)}
        d = decision.decide(a, ok)
        self.assertTrue(d["candidate"])
        self.assertFalse(d["eligible"])
        self.assertEqual(d["adoptCells"][0, 1], 7)
        r[1, 1, 0, 35, 1, 1] = 0.5499
        y[1, 1, 0, 35, 0, 1] = 0.0101
        b = score.compare(r, y)
        b["ordinary"] = a["ordinary"]
        e = decision.decide(b, ok)
        self.assertFalse(e["candidate"])
        np.testing.assert_array_equal(e["jointCells"], [8, 6])
        np.testing.assert_array_equal(e["literalCells"], [16, 15])
