"""Check minimax attainment, restoration and cap sensitivity without retraining."""

import unittest

import numpy as np
import rtm_repair_memodaydory_cone as cg
import rtm_repair_memodaydory_conegrade as grade


class ConeGrade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.epoch = cg.load_inputs()
        cls.raw = cg.freeze(cls.epoch)
        cls.results = grade.grade(cls.raw, cls.epoch)

    def test_prior_gap_and_direct_ceiling(self):
        r = self.results
        self.assertLess(r["priorJoint"], r["minimax"][0])
        self.assertGreater(r["minimax"][2], max(r["minimax"][:2]))
        self.assertFalse(any(r["tiesDirect"]))
        self.assertEqual(r["minimaxCounts"], r["proof"]["optimal"])
        self.assertEqual(r["denominator"], r["proof"]["denominator"])

    def test_early_and_late(self):
        r = self.results
        self.assertEqual([c["unreachable"] for c in r["critical"]], [68, 54, 42])
        self.assertTrue(all(c["criticalNormMultiplier"] > 1 for c in r["critical"]))
        self.assertEqual(r["extraOverMargin"], 0)

    def test_stages(self):
        a = np.array(self.results["stageJointCounts"])
        np.testing.assert_array_equal(a[:, :2], a[:, 2:])
        np.testing.assert_array_equal(a[0], a[2])
        self.assertTrue((a[:, 0] > a[:, 1]).all())
