"""Synthetic historical-prior, inversion and matched-schedule checks."""

import unittest

import numpy as np
from rtm_repair_memolinkchallenge_metrics import metrics
from test_repair_memolinkexpand_metrics import TABLE


def fixture():
    row = np.arange(8192)
    state, code, following = (row // 8) % 4, row % 8, 1 + row % 3
    flipped = row % 4 == 0
    current = np.repeat(TABLE[code, state, None], 21, axis=1)
    future = np.repeat(TABLE[code, None, 1:], 21, axis=1)
    future[flipped, 1] ^= 1
    current[:4096, 2] ^= 1
    current[code == 1, 5] ^= 1
    future[code >= 6, 10] ^= 1
    novel = np.zeros_like(current, dtype=bool)
    novel[:, 5] = code >= 6
    novel[:, 10] = (code == 1) | (code == 7)
    probe = np.tile([2, 3, 4], (8192, 21, 1))
    bits = np.column_stack((state // 2, state % 2, code // 4, code // 2 % 2, code % 2))
    answer = np.take_along_axis(bits[:, None, :], probe, axis=2)
    h = {
        "current": current,
        "future": future,
        "novel": novel,
        "probe": probe,
        "answer": answer,
    }
    return state, code, following, flipped, h


class ChallengeMetrics(unittest.TestCase):
    def test_prior_inversion_and_resampling(self):
        state, code, following, flipped, h = fixture()
        z = metrics(state, code, following, flipped, h)
        np.testing.assert_array_equal(z["flipN"], [6144, 2048])
        np.testing.assert_array_equal(z["flipHits"][:, 1], [[6144, 6144], [2048, 0]])
        np.testing.assert_array_equal(z["flipRate"][:, 1], [1, 0.5])
        np.testing.assert_array_equal(z["delta"], [0.125, 0.25, 0.125])
        draw = np.random.default_rng(815504).integers(32, size=(4096, 32))
        expected = np.percentile((draw < 16).mean(axis=1) / 2, [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][1], expected)
        np.testing.assert_array_equal(z["counts"], z["flipHits"].sum(axis=0))
        np.testing.assert_array_equal(z["byPair"].sum(0), z["counts"].sum(axis=1))
        np.testing.assert_array_equal(z["usage"].sum(-1), 8192)
        int_flags = metrics(state, code, following, flipped.astype(np.int64), h)
        for name in z:
            np.testing.assert_array_equal(z[name], int_flags[name])
        self.assertTrue(z["improved"])

    def test_detection_masks_compare_identical_rows(self):
        z = metrics(*fixture())
        np.testing.assert_array_equal(z["detectN"], [2048, 2048, 3072])
        np.testing.assert_array_equal(z["novelCounts"][5], [2048, 0, 3072])
        np.testing.assert_array_equal(z["detectHits"][0], [[2048, 2048], [2048, 0]])
        np.testing.assert_allclose(
            z["detectRate"], [[1, 0.5], [0.75, 0.75], [5 / 6, 2 / 3]]
        )
        self.assertEqual(z["scheduleDelta"], 1 / 16)
        np.testing.assert_array_equal(z["scheduleInterval"], 1 / 16)

    def test_empty_detection_and_future_lookup(self):
        state, code, following, flipped, h = fixture()
        h["novel"][:, 10] = False
        h["future"][:, 0, 1] ^= 1
        following[:] = 2
        z = metrics(state, code, following, flipped, h)
        np.testing.assert_array_equal(z["counts"][0], [8192, 0])
        np.testing.assert_array_equal(z["detectN"], [2048, 0, 2048])
        np.testing.assert_array_equal(z["detectRate"][1], 0)
        np.testing.assert_array_equal(z["detectRate"][0], z["detectRate"][2])

    def test_thresholds_and_uncertainty(self):
        for col, misses in ((1, 2), (2, 2), (10, 11)):
            args = fixture()
            h = args[-1]
            h["current"][:, col] = h["current"][:, 0]
            h["future"][:, col] = h["future"][:, 0]
            wrong = h["current"][:, col].reshape(32, 256)
            wrong[:, :misses] ^= 1
            self.assertTrue(metrics(*args)["improved"])
            wrong[:, misses - 1] ^= 1
            self.assertFalse(metrics(*args)["improved"])
        args = fixture()
        args[-1]["current"][256:, 2] = args[-1]["current"][256:, 0]
        z = metrics(*args)
        self.assertGreater(z["delta"][1], 0.002)
        self.assertEqual(z["interval"][1, 0], 0)
        self.assertFalse(z["improved"])

    def test_invalid_flag(self):
        state, code, following, flipped, h = fixture()
        with self.assertRaisesRegex(ValueError, "flipped"):
            metrics(state, code, following, flipped + 1, h)
