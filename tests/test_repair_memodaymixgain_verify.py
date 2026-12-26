"""Synthetic checks of independent graded-write reconstruction."""

import unittest

import numpy as np
from rtm_repair_memodaymixgain_verify import (
    accuracy,
    features,
    levels,
    paths,
    verify_scores,
)

eq = np.testing.assert_array_equal


class MixGainVerification(unittest.TestCase):
    def test_endpoint_projection_and_symmetry(self):
        x = np.zeros((2, 64, 4, 2), np.float32)
        x[0] = [2, 5]
        x[1] = [-3, -2]
        head = {
            "avgX_loc": np.zeros((2, 2)),
            "avgX_sd": np.ones((2, 2)),
            "avgX_w": np.eye(2),
            "avgX_bias": np.array([0.0, 1.0]),
        }
        plain = np.arange(256.0).reshape(64, 4)
        hint = (np.arange(256).reshape(16, 16) % 3 - 1).astype(np.int8)
        data = features(x, head, plain, hint)
        eq(data.shape, (64, 4, 5))
        eq(data[..., 0], plain)
        eq(data[0, 0], [0, 5, 6, -1, 0])
        eq(data[1, 0], [4, 7, 6, 0, 1])
        eq(data[..., 3], hint.reshape(64, 4))
        eq(data[..., 4], hint.reshape(64, 4) == 0)
        eq(data, features(x[::-1], head, plain.reshape(16, 16), hint))

    def test_exact_boundaries(self):
        prob = np.array(
            [0, np.nextafter(1 / 3, 0), 1 / 3, 0.5, np.nextafter(2 / 3, 0), 2 / 3, 1]
        )
        eq(levels(prob), [0, 0, 1, 1, 1, 2, 2])
        for invalid in (-0.01, 1.001, np.nan, np.inf):
            with self.assertRaises(ValueError):
                levels(np.asarray([invalid]))

    def test_graded_reader_map_and_controls(self):
        old = np.arange(26 * 3 * 16 * 16, dtype=np.float32).reshape(26, 3, 16, 16)
        pred = old[:8] + 30000
        boost = -pred
        prob = np.zeros((16, 16))
        prob[0, :5] = [0, 1 / 3, 0.5, 2 / 3, 1]
        new = paths(old, pred, boost, prob)
        for j in (0, 3, 4, 5, 6, 7, 23):
            r = 1 if j == 23 else j
            eq(new[j, :, 0, 0], np.repeat(pred[r, 1, 0, 0], 3))
            eq(new[j, :, 0, 1:3], pred[r, :, 0, 1:3])
            eq(new[j, :, 0, 3:5], boost[r, :, 0, 3:5])
        eq(new[8], new[0, ::-1])
        eq(new[9], new[0])
        eq(new[24, :, 0, :2], np.tile(pred[0, 1, 0, :2], (3, 1)))
        eq(new[24, :, 0, 2:5], boost[0, :, 0, 2:5])
        eq(new[25], old[0])
        eq(new[1:3], old[1:3])
        eq(new[10:23], old[10:23])

    def test_accuracy_splits_both_domains(self):
        prob = np.zeros((2, 16, 16))
        facts = np.zeros((16, 16, 2), bool)
        facts[..., 1] = True
        prob[0, 0:4] = 0.5
        prob[0, 8:12] = 1.0
        prob[1, 12:] = 0.5
        eq(accuracy(prob, facts), [[0.5, 1.0, 0.0], [0.25, 0.0, 0.5]])

    def test_check_before_hook_mask(self):
        context = np.zeros((2, 2, 26, 2, 16))
        context[:, :, 0] = 0.5
        mean = context.sum(-1).mean(-1)
        gain = mean[:, :, :1] - mean
        groups = np.zeros((2, 2, 26, 2), int)
        groups[..., 1] = 2 * context.sum((-1, -2))
        acc = np.full((2, 3), 0.75)
        saved = {
            "context": context,
            "mean": mean,
            "gain": gain,
            "ci": np.repeat(gain[..., None], 2, axis=-1),
            "accuracy": acc,
            "groupSum": groups,
            "restored": np.asarray(True),
            "improved": np.ones(2, bool),
            "superior": np.ones(2, bool),
        }
        hooks = np.array([False, True])
        gates = verify_scores(saved, context, groups, acc, hooks)
        for key in ("improved", "superior"):
            eq(gates[key], hooks)
        saved["improved"][0] = False
        with self.assertRaises(AssertionError):
            verify_scores(saved, context, groups, acc, hooks)
