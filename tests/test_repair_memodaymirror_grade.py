"""Verify role-reversal cache comparisons and per-backbone accuracy gates."""

import unittest

import numpy as np
import rtm_repair_memodaymirror_grade as mirror
from test_repair_memodayrank_grade import _fixture


class MirrorGrade(unittest.TestCase):
    def both(self, pred, pairs, perm):
        out = mirror.grade(pred, pairs, perm)
        replay = mirror.recount(pred, pairs, perm)
        self.assertEqual(out.keys(), replay.keys())
        for key, val in out.items():
            np.testing.assert_array_equal(val, replay[key], strict=True, err_msg=key)
        return out

    def test_fixed_contrasts_and_shuffled_groups(self):
        pred, pairs, perm, target = _fixture()
        rng = np.random.default_rng(73)
        pred = pred[:, :, :6]
        good = rng.random(pred.shape) < np.linspace(0.1, 0.9, 6)[:, None, None]
        pred = np.where(good, target, (target + 1) % 8)
        out = self.both(pred, pairs, perm)
        np.testing.assert_array_equal(out["target"], target)
        opposite = perm.argsort()[perm ^ 2]
        scores = np.stack((good, good & good[..., opposite, :]), axis=2)
        np.testing.assert_array_equal(out["bySeed"], scores.mean((-2, -1)))
        rate = scores.mean((1, 4, 5))
        np.testing.assert_array_equal(out["rate"], rate)
        for key, flag in (
            ("byPolicy", np.isin(perm % 4, [1, 2])),
            ("byLanguage", perm % 8 >= 4),
        ):
            for i in range(2):
                expected = good[..., flag == i, :].mean(axis=(1, 3, 4))
                np.testing.assert_array_equal(out[key][:, i], expected)
        np.testing.assert_allclose(out["delta"], rate[..., :1] - rate[..., 1:])
        self.assertEqual(out["interval"].shape, (2, 2, 5, 2))
        np.testing.assert_array_equal(
            out["passed"], (out["delta"] >= 0.02) & (out["interval"][..., 0] > 0)
        )

    def test_direct_tie_and_dominance_with_preserved_caches(self):
        pred, pairs, perm, target = _fixture()
        pred[:, :, [1, 3]] = target
        pred[:, :, 5] = pairs[:, 0]
        pred[0, :, 2] = target
        out = self.both(pred[:, :, :6], pairs, perm)
        np.testing.assert_array_equal(out["directClose"], [True, True])
        np.testing.assert_array_equal(out["directBetter"], [False, True])
        np.testing.assert_array_equal(out["delta"][1, 0], [0, 1, 0, 1, 0.5])
        np.testing.assert_array_equal(out["delta"][1, 1], [0, 1, 0, 1, 1])

    def test_both_metrics_required(self):
        pred, pairs, perm, target = _fixture()
        pred[:, :, 0] = pairs[:, 0]
        pred[0, :, 2, :, :12] = target[:, :12]
        out = self.both(pred[:, :, :6], pairs, perm)
        np.testing.assert_array_equal(out["delta"][0, :, 1], [0.125, -0.375])
        np.testing.assert_array_equal(out["passed"][1, :, 1], [True, False])
        np.testing.assert_array_equal(out["directClose"], [False, True])
        np.testing.assert_array_equal(out["directBetter"], [False, False])

    def test_crossed_intervals_match_registered_draws(self):
        pred, pairs, perm, target = _fixture()
        pred[:, :, 2][:, :, perm < 128, :16] = target[perm < 128, :16]
        out = self.both(pred[:, :, :6], pairs, perm)
        draws = np.random.default_rng(863703).integers(32, size=(4096, 2, 32))
        correct = (draws < 16).mean(axis=-1).prod(axis=1)
        expected = np.percentile(1 - correct, [2.5, 97.5])
        np.testing.assert_array_equal(out["interval"][0, 1, 1], expected)

    def test_invalid_inputs(self):
        pred, pairs, perm, _ = _fixture()
        panel = pred[:, :, :6]
        for fn in (mirror.grade, mirror.recount):
            for args in (
                (pred, pairs, perm),
                (panel.astype(np.int32), pairs, perm),
                (panel, pairs[:, [0, 0]], perm),
                (panel, pairs, perm % 255),
                (panel + 8, pairs, perm),
            ):
                with self.assertRaises(ValueError):
                    fn(*args)
