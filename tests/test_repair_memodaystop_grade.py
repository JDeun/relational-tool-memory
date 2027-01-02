"""Test adaptive control vetoes and the separate fixed-budget comparison."""

import unittest

import numpy as np
import rtm_repair_memodayrank_grade as rank
import rtm_repair_memodaystop_grade as stop
from test_repair_memodaygain_grade import fixture


class StopGrade(unittest.TestCase):
    def both(self, pred, pairs, permutation):
        primary = stop.grade(pred, pairs, permutation)
        replay = stop.recount(pred, pairs, permutation)
        self.assertEqual(primary.keys(), replay.keys())
        for k, value in primary.items():
            np.testing.assert_array_equal(value, replay[k], strict=True, err_msg=k)
        return primary

    def test_slot_order_and_original_draws(self):
        pred, pairs, perm, target = fixture()
        rng = np.random.default_rng(912)
        panel = np.where(rng.random(pred.shape) < 0.55, target, pred)
        original = rank.grade(panel[:, :, :22], pairs, perm, seed=861903)
        out = self.both(panel, pairs, perm)
        self.assertEqual(out["delta"].shape, (2, 2, 15))
        self.assertEqual(out["interval"].shape, (2, 2, 15, 2))
        self.assertEqual(out["passed"].shape, (2, 2, 15))
        self.assertEqual(out["nonInferior"].shape, (2,))
        self.assertEqual(out.keys(), original.keys() | {"nonInferior"})
        for k in ("rate", "bySeed", "byLanguage", "byPolicy"):
            self.assertEqual(out[k].shape[-1], 26)
            np.testing.assert_array_equal(out[k][..., :22], original[k])
        for k in ("delta", "interval", "passed"):
            np.testing.assert_array_equal(out[k][:, :, :9], original[k])
        expected = out["rate"][..., :1] - out["rate"][..., [15, 21, 22, 23, 24, 25]]
        np.testing.assert_allclose(out["delta"][..., 9:], expected, atol=1e-15)

    def test_fixed_tie_noninferior_and_linear_tie_veto(self):
        pred, pairs, perm, target = fixture()
        pred[:, :, 24] = target
        pred[1, :, 25] = target
        out = self.both(pred, pairs, perm)
        np.testing.assert_array_equal(out["delta"][:, :, 13], 0)
        np.testing.assert_array_equal(out["passed"][:, :, 13], False)
        np.testing.assert_array_equal(out["nonInferior"], [True, True])
        np.testing.assert_array_equal(out["eligible"], [True, False])
        np.testing.assert_array_equal(out["delta"][:, :, 14], [[1, 1], [0, 0]])
        np.testing.assert_array_equal(out["delta"][:, :, 2], 1)

    def test_pair_loss_can_fail_noninferiority_alone(self):
        pred, pairs, perm, target = fixture()
        pred[0, :, 24] = target
        # One lost member of a reversal per family on 8 orders in one seed.
        pred[0, 0, 0, perm % 8 == 0, :8] ^= 1
        out = self.both(pred, pairs, perm)
        np.testing.assert_array_equal(out["eligible"], [True, True])
        np.testing.assert_array_equal(out["nonInferior"], [False, True])
        draws = np.random.default_rng(861903).integers(32, size=(4096, 2, 32))
        share = (draws[:, 1] < 8).mean(1)
        expected = np.quantile(-share / 24, [0.025, 0.975])
        np.testing.assert_allclose(out["interval"][0, :, 13], [expected, expected * 2])
        self.assertGreater(out["interval"][0, 0, 13, 0], -0.02)
        self.assertLess(out["interval"][0, 1, 13, 0], -0.02)
