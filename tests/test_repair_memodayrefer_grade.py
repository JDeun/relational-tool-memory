"""Check ten fixed recheck policies against synthetic crossed panels."""

import unittest

import numpy as np
import rtm_repair_memodayrank_grade as rank
import rtm_repair_memodayrefer_grade as refer
from test_repair_memodayrank_grade import _fixture


class ReferGrade(unittest.TestCase):
    def both(self, pred, pairs, perm):
        result = refer.grade(pred, pairs, perm)
        replay = refer.recount(pred, pairs, perm)
        self.assertEqual(result.keys(), replay.keys())
        for key, value in result.items():
            np.testing.assert_array_equal(value, replay[key], strict=True, err_msg=key)
        return result

    def test_all_rates_and_fixed_differences(self):
        pred, pairs, perm, target = _fixture()
        pred = np.where(
            np.random.default_rng(87).random(pred.shape) < 0.55, target, pred
        )
        old = rank.grade(pred, pairs, perm, seed=863103)
        out = self.both(pred[:, :, :10], pairs, perm)
        np.testing.assert_array_equal(out["target"], target)
        for key in ("rate", "bySeed", "byLanguage", "byPolicy"):
            np.testing.assert_array_equal(out[key], old[key][..., :10])
        self.assertEqual(out["interval"].shape, (2, 2, 7, 2))
        self.assertEqual(out["passed"].shape, (2, 2, 7))
        rates = old["rate"]
        np.testing.assert_allclose(out["delta"], rates[..., :1] - rates[..., 1:8])
        np.testing.assert_array_equal(
            out["passed"], (out["delta"] >= 0.02) & (out["interval"][..., 0] > 0)
        )

    def test_only_first_seven_controls_gate_both_metrics(self):
        pred, pairs, perm, target = _fixture()
        pred = pred[:, :, :10]
        pred[:, :, 8:] = target
        pred[:, :, 2] = pairs[:, 0]
        pred[1, :, 7] = target
        out = self.both(pred, pairs, perm)
        np.testing.assert_array_equal(out["eligible"], [True, False])
        np.testing.assert_array_equal(out["delta"][0, :, 1], [0.5, 1.0])
        np.testing.assert_array_equal(out["passed"][1, :, :6], True)
        np.testing.assert_array_equal(out["passed"][1, :, 6], False)
        pred[0, :, 0] = pairs[:, 0]
        pred[0, :, 2] = (target + 1) % 8
        out = self.both(pred, pairs, perm)
        np.testing.assert_array_equal(out["passed"][0, 0], True)
        np.testing.assert_array_equal(out["passed"][0, 1], False)
        np.testing.assert_array_equal(out["eligible"], False)

    def test_crossed_resampling(self):
        pred, pairs, perm, target = _fixture()
        pred[:, :, 6][:, :, perm < 128, :16] = target[perm < 128, :16]
        out = self.both(pred[:, :, :10], pairs, perm)
        draws = np.random.default_rng(863103).integers(32, size=(4096, 2, 32))
        loss = (draws < 16).mean(axis=-1).prod(axis=1)
        expected = np.percentile(1 - loss, [2.5, 97.5])
        np.testing.assert_array_equal(out["interval"][0, 1, 5], expected)

    def test_shape_and_dtype(self):
        pred, pairs, perm, _ = _fixture()
        for fn in (refer.grade, refer.recount):
            for bad in (pred, pred[:, :, :9], pred[:, :, :10].astype(np.int32)):
                with self.assertRaises(ValueError):
                    fn(bad, pairs, perm)
