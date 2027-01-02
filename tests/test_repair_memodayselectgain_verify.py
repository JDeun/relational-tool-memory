import unittest

import numpy as np
from rtm_repair_memodayselectgain_verify import (
    choices,
    contexts,
    controls,
    masks,
    paths,
    physical,
)

eq = np.testing.assert_array_equal


class SelectGainVerification(unittest.TestCase):
    def test_lexical_fallback_is_plain(self):
        margin = np.zeros((2, 16, 16))
        margin[0, 0, :4] = [1, -1, 1, 0]
        margin[1, 0, :4] = [-1, 1, 1, -1]
        hint = np.zeros((16, 16), np.int8)
        hint[0, :4] = [0, 0, -1, 1]
        use = choices(margin, hint)
        eq(use[:, 0, :4], [[1, 0, 1, 0], [0, 1, 1, 0], [0, 1, 0, 1]])
        margin[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            choices(margin, hint)

    def test_all_reader_indices_and_fallbacks(self):
        pred = np.arange(8 * 3 * 16 * 16, dtype=np.float32).reshape(8, 3, 16, 16)
        boost = -pred - 100
        use = np.zeros((3, 16, 16), bool)
        use[:, 0, :3] = np.eye(3, dtype=bool)
        out = paths(pred, boost, use)
        for arm, reader, kind in [
            (0, 0, 0),
            (23, 1, 0),
            (10, 0, 1),
            (11, 0, 2),
            (25, 4, 1),
        ] + [(j, j, 0) for j in range(3, 8)]:
            eq(out[arm, :, 0, kind], boost[reader, :, 0, kind])
            for column in {0, 1, 2, 3} - {kind}:
                eq(out[arm, :, 0, column], np.repeat(pred[reader, 1, 0, column], 3))
        eq(out[1:3], pred[[0, 2]])
        eq(out[8], out[0, ::-1])
        eq(out[9], out[0])
        eq(out[12], boost[0])
        eq(out[13:18], pred[3:])
        eq(out[18:23], boost[3:])
        eq(out[24, :, 0, 0], boost[0, :, 0, 0])
        eq(out[24, :, 0, 1:], pred[0, :, 0, 1:])

    def test_replay_uses_prior_only_for_arm_nine(self):
        ticks = np.zeros((5, 1, 2, 2, 4, 32), int)
        ticks[0, 0, 0, 0, 1::2, :16] = 8
        ticks[0, 0, 1, :, 1::2, 16:] = 4
        ticks[2] = 8
        labels = np.zeros((16, 16, 2), int)
        labels[..., 0] = 1
        truth = np.ones((1, 2, 32), int)
        truth[:, 1] = -1
        scores = np.zeros((2, 26, 3, 16, 16))
        scores[1, :, 2, 3, :6] = 1
        scores[1, :, 1, 3, :2] = 1
        scores[1, 8] = scores[1, 0, ::-1]
        result, groups = contexts(scores, ticks, truth, labels)
        eq(result.shape, (2, 2, 26, 1, 16))
        eq(result[1, 0, [0, 8, 9, 25], 0, 3], [19, 13, 16, 19])
        eq(result[1, 1, :, 0, 3], np.full(26, 16))
        eq(result[0], 16)
        eq(groups[..., 0], 0)
        eq(groups[..., 1], 2 * result.sum((-1, -2)))
        same, sums = contexts(scores, ticks, truth, np.ones_like(labels))
        eq(sums[..., 1], 0)
        eq(sums[..., 0], 2 * same.sum((-1, -2)))
        ticks[0, 0, 1, 0, 3, 3] = 8
        with self.assertRaises(AssertionError):
            contexts(scores, ticks, truth, labels)
        ticks[0, 0, 1, 0, 1::2, 3] = 2
        with self.assertRaises(ValueError):
            contexts(scores, ticks, truth, labels)

    def test_hook_errors_and_unbound(self):
        raw = {k: np.zeros((16, 3, 2)) for k in ("errors", "highError")}
        raw["unbound"] = np.zeros((24, 3))
        for key in ("errors", "highError"):
            raw[key][0, 0, 0] = 0.001
            self.assertTrue(controls(raw))
            raw[key][0, 0, 1] = 1e-12
            self.assertFalse(controls(raw))
            raw[key][0, 0] = [0.0011, 0]
            self.assertFalse(controls(raw))
            raw[key][0, 0, 0] = -1
            with self.assertRaises(ValueError):
                controls(raw)
            raw[key].fill(0)
        raw["unbound"][3] = [0, 1, 2]
        self.assertFalse(controls(raw))
        raw["unbound"][3] = [1, 2, 2]
        self.assertFalse(controls(raw))

    def test_physical_endpoints_and_signs(self):
        scores = np.arange(3 * 16 * 16, dtype=np.float32).reshape(3, 16, 16)
        contrast = np.ones((16, 16))
        raw = {
            "margin": contrast.copy(),
            "physical": np.zeros((16, 2, 2, 16), np.float32),
        }
        actual = raw["physical"]
        actual[:, :, 0] = scores[::2].swapaxes(0, 1)
        self.assertTrue(physical(raw, contrast, scores))
        actual[0, 0, 0, 0] = 1e-7
        self.assertFalse(physical(raw, contrast, scores))
        actual[0, 0, 0, 0] = -1e-7
        self.assertTrue(physical(raw, contrast, scores))
        actual[1, 0, 1, 0] = 1e-9
        self.assertFalse(physical(raw, contrast, scores))
        actual[1, 0, 1, 0] = 0
        raw["margin"][0, 0] += 1e-6
        self.assertFalse(physical(raw, contrast, scores))

    def test_accuracy_and_paired_thresholds(self):
        gain = np.full((2, 2, 26), 8.0)
        gain[:, 1] = -1
        ci = np.ones((2, 2, 26, 2))
        accuracy = np.zeros((2, 3))
        accuracy[:, 0] = 0.65
        self.assertTrue(masks(gain, ci, accuracy, True)["superior"].all())
        gain[0, 0, 25] = 7.99
        gain[1, 1, 12] = -1.01
        passed = masks(gain, ci, accuracy, True)
        eq(passed["improved"], [True, False])
        eq(passed["superior"], [False, False])
        gain[1, 1, 12] = -1
        accuracy[1] = [0.649, 1, 1]
        ci[0, 0, 2, 0] = 0
        eq(masks(gain, ci, accuracy, True)["improved"], [False, False])
        self.assertFalse(masks(gain, ci + 1, accuracy, False)["improved"].any())
