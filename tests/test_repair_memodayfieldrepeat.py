"""Synthetic boundaries for R9287 pooled and blockwise replication decisions."""

import unittest

import numpy as np
import rtm_repair_memodayfieldrepeat_score as m

eq = np.testing.assert_array_equal


class FieldRepeatTest(unittest.TestCase):
    def setUp(self):
        # Pooled estimate followed by four blocks. Both policies sit at the
        # allowed gain and loss limits, including the stricter lower bounds.
        policy = [0.5, -0.5, 0.125, -0.25]
        lower = [0.1, -0.5, 0.05, -0.25]
        self.effect = np.tile(policy * 2 + [0.25, -0.25], (5, 1))
        low = np.tile(lower * 2 + [0.1, -0.25], (5, 1))
        self.ci = np.stack([low, self.effect + 0.125], axis=-1)

    def test_inclusive_boundaries_for_both_strategies_and_recovery(self):
        result = m.rules(self.effect, self.ci)
        for key, shape in (
            ("adopt", (5, 2)),
            ("robust", (5, 2)),
            ("replicated", (2,)),
            ("recover", (5,)),
        ):
            self.assertEqual(result[key].dtype, np.dtype(bool))
            eq(result[key], np.ones(shape, bool))

    def test_three_blocks_suffice_but_two_do_not(self):
        self.ci[4, 0, 0] = 0
        self.ci[1:3, 6, 0] = 0
        result = m.rules(self.effect, self.ci)
        eq(result["adopt"][:, 0], [True, True, True, True, False])
        eq(result["adopt"][:, 1], [True, False, False, True, True])
        eq(result["robust"], result["adopt"])
        eq(result["replicated"], [True, False])

    def test_all_blocks_cannot_replace_pooled_adoption(self):
        self.ci[0, 2, 0] = 0
        self.ci[0, 4, 0] = 0
        result = m.rules(self.effect, self.ci)
        eq(result["adopt"][0], False)
        eq(result["adopt"][1:], True)
        eq(result["replicated"], [False, False])
        eq(result["recover"], True)

    def test_loss_interval_only_changes_robustness(self):
        for arm in range(2):
            for contrast in (1, 3):
                with self.subTest(arm=arm, contrast=contrast):
                    ci = self.ci.copy()
                    col = 4 * arm + contrast
                    ci[:, col, 0] = np.nextafter(ci[:, col, 0], -np.inf)
                    result = m.rules(self.effect, ci)
                    eq(result["adopt"], True)
                    eq(result["robust"][:, arm], False)
                    eq(result["robust"][:, 1 - arm], True)
                    eq(result["replicated"], [True, True])

    def test_one_float_below_each_mean_limit_is_rejected_without_rounding(self):
        for arm in range(2):
            for contrast in (0, 1, 3):
                with self.subTest(arm=arm, contrast=contrast):
                    effect, ci = self.effect.copy(), self.ci.copy()
                    col = 4 * arm + contrast
                    effect[0, col] = np.nextafter(effect[0, col], -np.inf)
                    ci[0, col, 0] = min(ci[0, col, 0], effect[0, col])
                    result = m.rules(effect, ci)
                    eq(result["adopt"][0, arm], False)
                    eq(result["robust"][0, arm], False)
                    eq(result["adopt"][0, 1 - arm], True)
                    eq(result["replicated"], np.arange(2) != arm)

    def test_recovery_uses_only_final_quarter_gain_and_permanent_loss(self):
        self.effect[1, 8] = np.nextafter(0.25, -np.inf)
        self.ci[2, 8, 0] = 0
        self.effect[3, 9] = np.nextafter(-0.25, -np.inf)
        self.ci[3:, 9, 0] = -0.4
        result = m.rules(self.effect, self.ci)
        eq(result["recover"], [True, False, False, False, True])
        eq(result["adopt"], True)
        eq(result["robust"], True)
        eq(result["replicated"], [True, True])
