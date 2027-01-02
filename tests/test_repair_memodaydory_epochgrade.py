"""Regression and negative checks for the three exact synthetic worlds."""

import unittest

import numpy as np
import rtm_repair_memodaydory_epoch as ep
import rtm_repair_memodaydory_epochgrade as gr


class ConditionalMassTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = ep.freeze()
        cls.result = gr.grade(cls.raw)

    def test_independent_equals_balanced_mixture(self):
        w = gr.mass(self.raw["events"])
        np.testing.assert_array_equal(w[0] + w[2], w[1] * 2)
        count = np.array(self.result["countsByReset"])
        np.testing.assert_array_equal(count[0] + count[2], count[1] * 2)
        np.testing.assert_array_equal(count[0, :, 3], count[2, :, 3])
        np.testing.assert_array_equal(count[:, :, 0, 5, 2], gr.PER_RESET * 3 // 4)

    def test_baselines_and_negative_links(self):
        check = self.result["gates"]
        self.assertTrue(check["primary"])
        self.assertTrue(check["resetImprovesAll"])
        self.assertFalse(any(check["beatsDirectByWorld"]))
        self.assertFalse(check["softWorstImprovesBoth"])
        np.testing.assert_allclose(np.array(self.result["accuracy"])[:, 4, 0, 2], 2 / 3)

    def test_mass_rejects_missing_case(self):
        with self.assertRaises(ArithmeticError):
            gr.mass(self.raw["events"][1:])

    def test_restored_predictions(self):
        phases = self.result["softJointStages"]
        self.assertEqual(phases[:2], phases[2:])
        self.assertNotEqual(phases[0], phases[1])
        self.assertEqual(self.result["independentCounts"]["cells"], 540)
