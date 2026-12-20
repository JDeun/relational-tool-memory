"""Synthetic paired tests for the grouped-projection audit."""

import unittest

import numpy as np
from rtm_repair_group_check import verify


class TestRepairGroupCheck(unittest.TestCase):
    def setUp(self):
        self.target = np.tile([True, False, True, False], (36, 1))
        self.far = np.tile([False, False, True, True], (36, 1))
        self.p = np.full((2, 15, 36, 4), 0.5)
        self.p[:, 8] = self.target

    def trial(self):
        order = np.argsort(np.abs(self.p - 0.5), axis=-1, kind="stable")
        buy = np.zeros_like(self.p, dtype=bool)
        np.put_along_axis(buy, order[..., :1], True, axis=-1)
        ok = np.where(self.target, self.p >= 0.5, self.p < 0.5)
        return self.p, buy, ok | buy, ok | buy[:, 3:4], self.target, self.far

    def test_each_control_and_gate(self):
        result = verify(*self.trial())
        self.assertEqual(set(result), {"improved", "specific", "unique"})
        for flag in result.values():
            self.assertEqual(flag.dtype, np.bool_)
            np.testing.assert_array_equal(flag, [True, True])
        for arm in range(15):
            if arm == 8:
                continue
            with self.subTest(arm=arm):
                self.p[0, arm] = self.target
                flags = verify(*self.trial())
                self.assertEqual(flags["improved"][0], arm not in (0, 3))
                self.assertEqual(flags["specific"][0], arm not in (11, 12))
                self.assertEqual(flags["unique"][0], arm in (11, 12))
                self.p[0, arm] = 0.5

    def test_distinct_thresholds(self):
        # Two residuals of 1/8 yield mean Brier reduction 1/128.
        self.p[0, [0, 11, 12]] = [0.875, 0.125, 1, 0]
        self.p[1, 12] = [0.875, 0, 1, 0]
        flags = verify(*self.trial())
        np.testing.assert_array_equal(flags["specific"], [True, False])
        np.testing.assert_array_equal(flags["improved"], [False, True])
        np.testing.assert_array_equal(flags["unique"], [False, True])

    def test_exactly_two_paired_standard_errors(self):
        # Across 36 pairs the gains are [14, 14, 14, 6, 0, ...] / 32.
        # Their mean equals twice the sample SE. Treating cases as independent
        # would incorrectly pass this comparison.
        self.p[:, 0] = self.target
        self.p[:, 0, :3] = [0.25, 0.75, 0.25, 0.25]
        self.p[:, 0, 3] = [0.5, 0.5, 0.5, 0]
        self.p[1, 0, 4] = [0.5, 0, 1, 0]
        np.testing.assert_array_equal(verify(*self.trial())["improved"], [False, True])

    def test_matched_cost_only_blocks_unique(self):
        self.p[:, 8] = [1, 0.5, 1, 0]
        self.p[0, 0] = [0.625, 0.375, 0.625, 0.375]
        trial = self.trial()
        self.assertTrue(trial[2][0, [0, 8]].all())
        self.assertFalse(trial[3][0, 8].all())
        self.assertTrue(trial[3][0, 0].all())
        flags = verify(*trial)
        self.assertTrue(flags["improved"].all())
        np.testing.assert_array_equal(flags["unique"], [False, True])

    def test_far_fee_and_overall_failure(self):
        self.p[0, 8] = [1, 0, 0.75, 0]
        self.p[0, 3] = [0.5, 0.875, 0.625, 0.25]
        self.p[1, 8] = [0.375, 0.5, 1, 0]
        self.p[1, 0] = [0.51, 0.49, 0.51, 0.49]
        flags = verify(*self.trial())
        self.assertFalse(flags["improved"].any())
        self.assertTrue(flags["specific"].all())

    def test_detect_bad_inspections_labels_and_outcomes(self):
        for index, message in ((1, "tie"), (2, "own"), (3, "matched")):
            with self.subTest(index=index):
                trial = self.trial()
                trial[index][1, 14, 35] ^= [True, True, False, False]
                with self.assertRaisesRegex(ValueError, message):
                    verify(*trial)
        self.far[0] = self.target[0]
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            verify(*self.trial())
