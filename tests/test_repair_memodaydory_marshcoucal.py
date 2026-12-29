import unittest

import numpy as np
import rtm_repair_memodaydory_marshcoucal as b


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
        self.assertEqual(len(set(b.ARMS)), 32)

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

    def test_soft(self):
        self.p["calibration"].update(immediate="up", soft="down")
        self.p["calibration"]["rules"]["pair"] = "down"
        self.assertEqual(b.decision(self.p, "ownloss", None), "up")
        self.assertTrue(b.matches(self.p, "hitpair"))
        self.assertFalse(b.matches(self.p, "ownloss"))

    def test_next_error_changes_direction(self):
        v = b.fit.decide([[[-0.2, -1.0, -1.2, -1.0], [-0.3, -0.2, -0.5, -0.2]]], [1])
        self.assertEqual(v["rules"]["loss"], "up")
        self.assertEqual(v["rules"]["instant"], "down")

    def test_partition(self):
        mod = b
        y = np.ones(2)
        for changed in [False, True]:
            for i, (a, bv, eq) in enumerate(
                [
                    ([0.9, 0.1], [0.2, 0.1], True),
                    ([0.2, -0.4], [-0.1, 0.9], True),
                    ([0.2, 0.3], [-0.1, 0.9], False),
                ]
            ):
                a, bv = np.array(a), np.array(bv)
                cell, diff = mod.partition(a, bv, y, eq, changed)
                self.assertEqual(cell, i + 3 * int(changed))
                self.assertAlmostEqual(diff, (((bv - y) ** 2) - ((a - y) ** 2)).sum())

    def test_zero(self):
        a = np.array([-1.0e-14])
        c = np.array([0.0])
        self.assertEqual(b.partition(a, c, np.ones(1), True, False)[0], 0)
