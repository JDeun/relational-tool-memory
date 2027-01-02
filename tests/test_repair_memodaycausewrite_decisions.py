"""Synthetic cause, source, conditional control and paired threshold tests."""

import unittest

import numpy as np
from rtm_repair_memodaycausewrite_decisions import contexts, masks, paths


def sample():
    rng = np.random.default_rng(962601)
    scores = rng.integers(-1, 2, size=(2, 24, 3, 3, 16, 16)).astype(np.float32)
    ticks, cause, prior = np.tile(
        rng.integers(3, size=(3, 2, 2, 2, 2, 32), dtype=np.uint8), (1, 1, 1, 1, 2, 1)
    )
    truth = rng.choice([-1, 1], size=(2, 2, 32))
    labels = rng.random((16, 16, 2)) > 0.5
    return scores, ticks, cause, prior, truth, labels


class Decisions(unittest.TestCase):
    def test_paths(self):
        pred = np.arange(90 * 256, dtype=np.float32).reshape(3, 10, 3, 16, 16)
        legacy = -1 - np.arange(18 * 256, dtype=np.float32).reshape(6, 3, 16, 16)
        raw = {"pred": pred, "legacy": legacy}
        result = paths(raw)
        self.assertEqual(result.shape, (24, 3, 3, 16, 16))
        self.assertEqual(result.dtype, np.float32)
        for cause, sign in np.ndindex(3, 3):
            expected = np.stack(
                [
                    *pred[cause, :, sign],
                    pred[2, 0, sign],
                    pred[(1 - cause) % 3, 0, sign],
                    pred[2, 0, sign],
                    pred[cause, 0, 2 - sign],
                    *legacy[:, sign],
                    *pred[2, 3:5, sign],
                    *pred[:2, 0, sign],
                ]
            )
            np.testing.assert_array_equal(result[:, cause, sign], expected)
        legacy.flat[0] = np.inf
        with self.assertRaises(ValueError):
            paths(raw)

    def test_eventwise_counts(self):
        scores, ticks, cause, prior, truth, labels = sample()
        result, groups = contexts(scores, ticks, cause, prior, truth, labels)
        expected = np.zeros((2, 2, 24, 2, 16))
        counts = np.zeros((2, 2, 24, 2), np.int64)
        for history, regime, twin, site in np.ndindex(2, 2, 2, 32):
            row = history, regime, twin, 1, site
            ctx = site % 16
            target = labels[ctx, :, 0 if truth[history, twin, site] > 0 else 1]
            changed = labels[ctx, :, 0] != labels[ctx, :, 1]
            for arm in range(24):
                level = prior[row] if arm == 12 else ticks[row]
                response = scores[:, arm, cause[row], level, ctx] > 0
                ok = response == target
                expected[:, regime, arm, history, ctx] += ok.sum(-1) / 2
                counts[:, regime, arm, 0] += ok[:, ~changed].sum(-1)
                counts[:, regime, arm, 1] += ok[:, changed].sum(-1)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(groups, counts)

    def test_rollback_and_ranges(self):
        for j in (1, 2, 3):
            for phase in (2, 3):
                args = sample()
                route = args[j]
                idx = 1, 1, 0, phase, 14
                route[idx] = (route[idx] + 1) % 3
                with self.assertRaises(AssertionError):
                    contexts(*args)
            args = sample()
            args[j].flat[0] = 3
            with self.assertRaises(ValueError):
                contexts(*args)

    def test_gates(self):
        gain = np.full((2, 2, 24), 8.0)
        gain[:, 1] = -1
        gain[:, :, 0] = 0.0
        ci = np.ones((2, 2, 24, 2))
        self.assertTrue(all(v.all() for v in masks(gain, ci, True).values()))
        self.assertFalse(any(v.any() for v in masks(gain, ci, False).values()))
        gain[0, 0, 10:12] = 1.0
        gain[1, 0, 11] = 0.99
        gain[1, 1, 7] = -1.01
        ci[0, 0, 14, 0] = 0
        result = masks(gain, ci, np.asarray(True))
        np.testing.assert_array_equal(result["conditioned"], [True, False])
        np.testing.assert_array_equal(result["improved"], [False, True])
        np.testing.assert_array_equal(result["direct"], [True, False])
        self.assertFalse(result["superior"].any())
