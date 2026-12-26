"""Synthetic delivery folds and one-cache digit-offset predictions."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayoffset_policy as policy

eq = np.testing.assert_array_equal
BIAS = np.array([2.0, 4.0, -5.0])[:, None] * (np.arange(8) - 3.5)


def _pairs(n):
    a = np.arange(64 * n).reshape(64, n) % 8
    return np.stack((a, (a + 1) % 8), axis=-1)


def _scores(offers):
    a, b = np.eye(8)[offers].transpose(2, 0, 1, 3)
    rows = np.stack([np.zeros_like(a), a, b, a, b], axis=1)
    return rows + BIAS[[0, 1, 1, 2, 2], None]


class OffsetTest(unittest.TestCase):
    def test_offsets_and_invariance_to_offer_order(self):
        train = _pairs(16)
        scores = _scores(train).astype(np.float32)
        for pairs in (train, train[..., ::-1]):
            result = policy.fit(pairs, scores)
            np.testing.assert_allclose(result, BIAS, atol=1e-12)
            eq(result.dtype, np.float64)

    def test_disconnected_graph_minimum_norm(self):
        train = np.tile([2, 7], (64, 16, 1))
        expected = np.zeros((3, 8))
        expected[:, 7] = (BIAS[:, 7] - BIAS[:, 2]) / 2
        expected[:, 2] = -expected[:, 7]
        np.testing.assert_allclose(
            policy.fit(train, _scores(train)), expected, atol=1e-12
        )

    def test_no_self_fit_on_excluded_bilingual_family(self):
        train = _pairs(16)
        scores = _scores(train)
        scores[:16, 1:3] += 100 * BIAS[1]
        cv = policy.cv_joint(train, scores)
        eq(cv[0], 0)
        eq(cv[1, 0], 0)
        eq(cv[1, 1], 0)
        eq(cv[1, 2], 256)

    def test_one_state_ties_and_offer_mask(self):
        logits = np.array([200.0, 0, 0, 8, 0, 0, 0, 10])
        offsets = np.array([0, 0, 0, 0, 0, 0, 0, 2])
        self.assertEqual(policy.predict(logits, offsets, np.array([3, 7])), 3)
        with self.assertRaises(ValueError):
            policy.predict(logits, offsets, np.array([7, 3]))

    def test_report_reuses_internal_head_for_damage_and_restore(self):
        train, future = _pairs(16), _pairs(4)
        trace = _scores(future)[:, [0, 1, 2, 3, 4, 2, 1]]
        scores = np.stack([trace] * 4)
        other = scores.copy()
        other[2, :, 1] = other[2, :, 2]
        old = {
            8778: {"train": train},
            8780: {"trainScores": _scores(train)},
            8781: {"trainScores": _scores(train)},
        }
        new = {
            8803: {"future": future},
            8805: {"scores": scores},
            8806: {"scores": other},
        }
        pins = {n: str(n) for n in (*old, *new)}
        with (
            patch.object(policy.onestate, "read", side_effect=old.__getitem__),
            patch.object(policy.factor, "read", side_effect=new.__getitem__),
            patch.object(policy.data, "PINS", pins),
        ):
            meta, result = policy.report()
        self.assertEqual(meta["sources"], list(pins.values()))
        pred, cv = result["pred"], result["cvJoint"]
        self.assertEqual(pred.shape, (4, 2, 64, 7, 4))
        self.assertEqual(cv.shape, (2, 2, 3, 4))
        eq(pred.dtype, np.int64)
        eq(cv.dtype, np.int64)
        np.testing.assert_allclose(result["offsets"], np.stack([BIAS, BIAS]))
        eq(cv[:, 0], 0)
        eq(cv[:, 1, 0], 0)
        eq(cv[:, 1, 1:], 256)
        eq(pred[2, 1, :, 1], future[..., 1])
        eq(pred[2, 0, :, 1], future[..., 0])
        eq(pred[1, 1, :, 1], future[..., 0])
        eq(pred[2, 1, :, 5], future[..., 1])
        eq(pred[2, 1, :, 6], future[..., 0])
