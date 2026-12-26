"""Synthetic feature and paired intervention checks, independent of model data."""

import unittest

import numpy as np
from rtm_repair_offset_reference import features, linkage


class TestOffsetFeatures(unittest.TestCase):
    def setUp(self):
        self.current = np.array([[[1, 3], [3, 5]]], dtype=np.float32)
        self.anchors = np.array(
            [
                [
                    [[[2, 0], [4, 2]], [[-2, 2], [0, 0]]],
                    [[[0, 2], [2, 0]], [[1, 1], [1, 1]]],
                ]
            ],
            dtype=np.float32,
        )
        self.raw = np.array([[[6, 2], [1, 3]]])
        self.scores = np.array(
            [
                [
                    [[[9, 1], [0, 2]], [[1, 2], [2, 1]]],
                    [[[1, 2], [2, 1]], [[6, 2], [1, 3]]],
                ]
            ]
        )

    def test_explicit_margins_and_midpoint_projection(self):
        actual = features(self.current, self.anchors, self.raw, self.scores)
        self.assertEqual(actual.shape, (1, 2, 6))
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_allclose(
            actual, [[[3, 2, 3, np.tanh(0.5), 9, 1], [3, 1, -2, 0, -6, 1]]]
        )

    def test_topic_and_display_reversal(self):
        cur, old, raw, scores = self.current, self.anchors, self.raw, self.scores
        original = features(cur, old, raw, scores)
        reverse = features(cur, old[:, :, ::-1], raw, scores[:, :, ::-1])
        np.testing.assert_allclose(reverse, original * [1, 1, -1, -1, -1, 1])
        display = features(
            cur[:, ::-1], old[..., ::-1, :], raw[:, ::-1], scores[..., ::-1, :]
        )
        np.testing.assert_allclose(display, original * [-1, -1, -1, 1, 1, 1])

    def test_endpoint_and_float64_order_average(self):
        value = 2**24
        cur = np.full((2, 2, 1), value, dtype=np.float32)
        old = np.full((2, 2, 2, 2, 1), value, dtype=np.float32)
        old[:, :, 0] += 4
        cur[0, :, 0] += [2, 4]
        actual = features(
            cur, old, self.raw.repeat(2, axis=0), self.scores.repeat(2, axis=0)
        )
        np.testing.assert_allclose(actual[..., 3], np.tanh([[0.5, 0.5], [-1, -1]]))

    def test_invalid_or_nonfinite(self):
        with self.assertRaises(ValueError):
            features(self.current, self.anchors, self.raw, self.scores[..., 0])
        self.current[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            features(self.current, self.anchors, self.raw, self.scores)


class TestOffsetLinkage(unittest.TestCase):
    def setUp(self):
        self.cases = np.array([[1, 0], [0, 0], [1, 1], [0, 1]])
        self.h = np.full((12, 2, 2, 9, 2, 3), "old")
        self.h[..., 0] = "arg"
        for family, swap, topic in np.ndindex(12, 2, 2):
            recent = (family + topic + swap) % 2
            records = self.h[family, swap, topic]
            records[0, recent, 2] = "new"
            records[1, 1 - recent, 2] = "new"
            records[8, 1 - recent, 2] = "new"
            records[3, recent, 2] = "new"

    def test_each_channel_reads_only_its_linkage_and_trials(self):
        for n in (6, 12):
            signs = linkage(self.h[:n], self.cases)
            self.assertEqual(signs.shape, (n, 4, 2))
            for f in range(n):
                for j, (episode, relation) in enumerate(self.cases):
                    np.testing.assert_array_equal(
                        signs[f, j], [(-1) ** (f + episode), (-1) ** (f + relation + 1)]
                    )

    def test_reject_tied_or_unreversed_winners(self):
        for trial in (0, 8):
            h = self.h.copy()
            h[11, 1, 1, trial, :, 2] = "old"
            with self.assertRaises(ValueError):
                linkage(h, self.cases)
        self.h[2, 0, 1] = self.h[2, 0, 0]
        with self.assertRaises(ValueError):
            linkage(self.h, self.cases)

    def test_require_complete_cases(self):
        self.cases[1] = self.cases[2]
        with self.assertRaises(ValueError):
            linkage(self.h, self.cases)
