import unittest

import numpy as np
import rtm_repair_memodaydory_malachitekite as b


class Choice(unittest.TestCase):
    def setUp(self):
        self.p = {
            "threshold": 0.4,
            "rule": "down",
            "original_rule": "up",
            "calibration": {
                "strata": [0, 1],
                "rules": {"loss": "up", "given": "down", "instant": "up"},
            },
        }

    def test_rules(self):
        self.assertEqual(b.decision(self.p, "loss", None), "up")
        self.assertEqual(b.decision(self.p, "instant", None), "up")
        self.assertTrue(b.matches(self.p, "given"))
        self.assertFalse(b.matches(self.p, "earlier"))
        self.assertEqual(b.decision(self.p, "memory", None), "memory")
        self.assertEqual(len(set(b.ARMS)), 30)

    def test_ties(self):
        t = np.zeros(3)
        self.assertEqual(b.decision(self.p, "frugal", t), "ee")
        self.assertEqual(b.decision(self.p, "stratified", t), "he")
        self.assertEqual(b.decision(self.p, "frugal", [3.0, 0.0, 0.0]), "eh")
        self.p["calibration"]["strata"][1] = -1
        self.assertEqual(b.decision(self.p, "frugal", [3.0, 0.0, 0.0]), "he")

    def test_balanced(self):
        seq = b.schedule(np.random.default_rng(0))
        self.assertEqual(seq[5], seq[6])
        self.assertEqual(seq[7], seq[8])
        self.assertEqual(len(set(seq)), 7)

    def test_orientation(self):
        for k in (1, -1):
            w = (
                np.array([0.4, 0.2, 0.2, 0.2])
                if k == -1
                else np.array([0.2, 0.6, 0.1, 0.1])
            )
            self.assertEqual(
                b.fit.base.choose(w, self.p, "memory"), "he" if k == 1 else "eh"
            )
            self.assertEqual(
                b.fit.base.choose(w, self.p, "up"), "eh" if k == 1 else "he"
            )
