"""Check chronology and isolation of held-out trajectories."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_trust_stage_holdout as h


class Holdout(unittest.TestCase):
    def test_future(self):
        x = {"risk": np.zeros((3, 8))}
        x["risk"][1, 2:] = 0.1
        x["risk"][2, 6] = 0.1
        rules = [("risk", 0.1)] * 7
        self.assertEqual(h.choose(x, rules), [7, 2, 6])
        x["risk"][1, 3:] = 1.0
        self.assertEqual(h.choose(x, rules), [7, 2, 6])

    def test_training_only(self):
        for k in range(4):
            x = {"risk": np.tile(h.FAMILY[:, None] / 10, (1, 8))}
            g = x["risk"].copy()
            g[h.FAMILY == k] = np.nan

            def check(features, gain, k=k):
                self.assertEqual(gain.shape, (96, 8))
                self.assertTrue(np.isfinite(gain).all())
                self.assertFalse((features["risk"] == k / 10).any())
                return {"example": {"rules": [("risk", 0.5)] * 7, "actions": [7] * 96}}

            with patch.object(h, "fit", check):
                self.assertEqual(h.fold(x, g, k)["example"]["held"], [7] * 32)
