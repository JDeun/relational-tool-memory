"""Synthetic matched comparisons and diagnostic-only paths for R8605/06."""

import unittest

import numpy as np
import rtm_repair_memodaygain_grade as gain
import rtm_repair_memodayrank_grade as rank


def fixture():
    perm = np.random.default_rng(140).permutation(256)
    pairs = (np.arange(32)[:, None] + [1, 6]) % 8
    target = pairs[:, np.array([0, 1, 1, 0])[perm % 4]].T
    pred = np.broadcast_to((target + 1) % 8, (2, 3, 26, 256, 32)).copy()
    pred[:, :, 0] = target
    return pred, pairs, perm, target


class GainGrade(unittest.TestCase):
    def both(self, pred, pairs, perm):
        a = gain.grade(pred, pairs, perm)
        b = gain.recount(pred, pairs, perm)
        self.assertEqual(a.keys(), b.keys())
        for key, value in a.items():
            np.testing.assert_array_equal(value, b[key], strict=True, err_msg=key)
        return a

    def test_seed_and_previous_arms_unchanged(self):
        pred, pairs, p, target = fixture()
        random = np.random.default_rng(30)
        pred = np.where(random.random(pred.shape) < 0.6, target, pred)
        old = rank.grade(pred[:, :, :22], pairs, p, seed=860503)
        out = self.both(pred, pairs, p)
        self.assertEqual(old.keys(), out.keys())
        np.testing.assert_array_equal(out["target"], target)
        for key in ("rate", "bySeed", "byPolicy", "byLanguage"):
            self.assertEqual(out[key].shape[-1], 26)
            np.testing.assert_array_equal(out[key][..., :22], old[key])
        for key in ("delta", "interval", "passed"):
            self.assertEqual(out[key].shape[2], 13)
            np.testing.assert_array_equal(out[key][:, :, :9], old[key])
        expected = out["rate"][..., :1] - out["rate"][..., [15, 21, 22, 23]]
        np.testing.assert_allclose(out["delta"][..., 9:], expected)

    def test_one_extra_control_alone_can_veto(self):
        pred, pairs, p, target = fixture()
        # Both diagnostic readers are perfect. Their scores must not veto.
        pred[:, :, 24:] = target
        before = gain.grade(pred, pairs, p)
        np.testing.assert_array_equal(before["eligible"], [True, True])
        np.testing.assert_array_equal(before["rate"][..., 24:], 1)
        pred[0, :, 22] = target
        after = self.both(pred, pairs, p)
        np.testing.assert_array_equal(after["eligible"], [False, True])
        expect = before["passed"].copy()
        expect[0, :, 11] = False
        np.testing.assert_array_equal(after["passed"], expect)
        np.testing.assert_array_equal(after["delta"][:, :, 2], 1)
        np.testing.assert_array_equal(after["delta"][0, :, 11], 0)

    def test_both_policies_same_destination_and_matched_draws(self):
        pred, pairs, p, target = fixture()
        # One-sided success never satisfies the matched policy metric.
        pred[:, :, 15] = pairs[:, 0]
        # Perfect on half of families, half of orders, then their intersection.
        pred[:, :, 21][:, :, p < 128] = target[p < 128]
        pred[:, :, 22, :, :16] = target[:, :16]
        pred[:, :, 23][:, :, p < 128, :16] = target[p < 128, :16]
        out = self.both(pred, pairs, p)
        np.testing.assert_array_equal(
            out["delta"][0, :, 9:], [[0.5, 0.5, 0.5, 0.75], [1, 0.5, 0.5, 0.75]]
        )
        draws = np.random.default_rng(860503).integers(32, size=(4096, 2, 32))
        families, orders = (draws < 16).mean(axis=2).T
        for i, success in enumerate((families, orders, families * orders), start=10):
            interval = np.quantile(1 - success, [0.025, 0.975])
            np.testing.assert_allclose(out["interval"][0, 0, i], interval)
            np.testing.assert_allclose(out["interval"][1, 1, i], interval)

    def test_reject_corrupt_diagnostics(self):
        pred, pairs, p, _ = fixture()
        pred[1, 0, 25, 0, 12] = 8
        for fn in (gain.grade, gain.recount):
            for invalid in (pred, pred[:, :, :22], pred.astype(float)):
                with self.assertRaises(ValueError):
                    fn(invalid, pairs, p)
