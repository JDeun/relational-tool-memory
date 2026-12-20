"""Synthetic selective repair trials with no model or archive inputs."""

import unittest

import numpy as np
from rtm_repair_select_check import verify


class TestRepairSelectCheck(unittest.TestCase):
    def setUp(self):
        self.target = np.tile([True, False, True, False], (12, 1))
        self.far = np.tile([False, False, True, True], (12, 1))
        self.mode = np.tile([2, 1, 2, 1], (2, 12, 1))
        self.base = np.full((2, 8, 12, 4), 0.5)
        self.base[:, 0] = [1, 0.5, 1, 0.5]
        self.base[:, 1] = [0.5, 0, 0.5, 0]

    def trial(self):
        routes = ((3, 1, 0), (3, 4, 4), (3, 4, 5), (3, 4, 6), (3, 4, 7))
        extra = np.stack(
            [np.choose(self.mode, [self.base[:, a] for a in arms]) for arms in routes],
            axis=1,
        )
        p = np.concatenate([self.base, extra], axis=1)
        order = np.argsort(np.abs(p - 0.5), axis=-1, kind="stable")
        buy = np.zeros_like(p, dtype=bool)
        np.put_along_axis(buy, order[..., :1], True, axis=-1)
        ok = np.where(self.target, p >= 0.5, p < 0.5)
        return p, buy, ok | buy, ok | buy[:, 3:4], self.target, self.far, self.mode

    def test_joint_usage_and_strict_cost_gain(self):
        for flag in verify(*self.trial()).values():
            np.testing.assert_array_equal(flag, [True, True])
        self.mode[0] = 1
        self.base[1, 0] = self.target
        result = verify(*self.trial())
        self.assertFalse(result["passed"].any())
        self.assertFalse(result["unique"].any())

    def test_far_inspection_fee_even_when_all_far_repairs_succeed(self):
        self.base[0, 0] = [1, 0.5, 0.75, 0.5]
        self.base[0, 3] = [0.5, 0.875, 0.625, 0.25]
        trial = self.trial()
        self.assertTrue(trial[2][0, [3, 8], :, 2:].all())
        np.testing.assert_array_equal(verify(*trial)["passed"], [False, True])

    def test_matched_inspection_blocks_only_unique(self):
        self.base[:, 1] = [0.5, 0.5, 0.5, 0]
        self.base[0, 2] = [0.625, 0.375, 0.625, 0.375]
        trial = self.trial()
        self.assertTrue(trial[2][0, [2, 8]].all())
        self.assertFalse(trial[3][0, 8].all())
        self.assertTrue(trial[3][0, 2].all())
        result = verify(*trial)
        np.testing.assert_array_equal(result["passed"], [True, True])
        np.testing.assert_array_equal(result["unique"], [False, True])

    def test_selective_external_control_and_preinspection_precision(self):
        # The external reader is perfect only after it borrows lexical scores.
        self.base[0, 4] = self.base[0, 1]
        self.base[0, 7] = self.base[0, 0]
        # Only two pairs contribute to the off-versus-joint Brier saving.
        self.base[1, 3, 2:] = self.target[2:]
        result = verify(*self.trial())
        np.testing.assert_array_equal(result["passed"], [True, False])
        self.assertFalse(result["unique"].any())

    def test_mode_routes_and_malformed_observations(self):
        self.mode[:, 0] = 0
        valid = self.trial()
        verify(*valid)
        for arm in range(8, 13):
            with self.subTest(arm=arm):
                bad = valid[0].copy()
                bad[1, arm, 0, 1] = 0.75
                with self.assertRaisesRegex(ValueError, "forecast"):
                    verify(bad, *valid[1:])
        for index, message in ((1, "tie break"), (2, "own"), (3, "matched")):
            with self.subTest(index=index):
                bad = list(self.trial())
                bad[index][0, 3, 0] ^= [True, True, False, False]
                with self.assertRaisesRegex(ValueError, message):
                    verify(*bad)

    def test_invalid_modes_and_unbalanced_labels(self):
        valid = self.trial()
        self.mode[0, 1, 2] = -1
        with self.assertRaisesRegex(ValueError, "mode"):
            verify(*valid)
        self.mode[0, 1, 2] = 2
        self.far[3] = self.target[3]
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            verify(*valid)
