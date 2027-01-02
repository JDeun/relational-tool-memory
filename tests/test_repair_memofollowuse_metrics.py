"""Synthetic threshold, accounting and resampling tests for R8180."""

import unittest

import numpy as np
from rtm_repair_memofollowuse_metrics import metrics


class TestFollowUseMetrics(unittest.TestCase):
    def setUp(self):
        self.kind = np.arange(8192) % 8
        self.truth = np.zeros((8192, 2, 2), bool)
        self.answers = np.ones((2, 8192, 2, 2, 6, 3, 20), bool)

    def test_counts_and_separate_gates(self):
        self.truth[:, 0, 1] = True
        truth = self.truth
        self.answers[:] = ~truth[None, ..., None, None, None]
        self.answers[..., 1:, :, :] = truth[None, ..., None, None, None]
        self.answers[..., 0, 2, 0] = truth
        self.answers[0, ..., 0, 1, 19] = truth
        self.answers[1, ..., 0, 0, 0] = truth
        self.answers[0, ::8, 0, :, 0, 0, 0] = truth[::8, 0]
        x = metrics(self.answers, truth, self.kind)
        np.testing.assert_array_equal(x["kindN"], np.full(8, 1024))
        np.testing.assert_array_equal(x["counts"][:, 1:], 32768)
        np.testing.assert_array_equal(x["counts"], x["times"].sum(1))
        np.testing.assert_array_equal(x["times"][0, :, 0, 0, 0], [2048, 0])
        np.testing.assert_array_equal(x["rate"], x["counts"] / 32768)
        np.testing.assert_array_equal(x["byKind"].sum(1), x["counts"][:, 0, :, 0])
        np.testing.assert_array_equal(x["byKind"][0, 0], [2048, 0, 4096])
        np.testing.assert_array_equal(x["byKind"][0, 1:, 0], 0)
        expected = [[15 / 16, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]]
        np.testing.assert_array_equal(x["delta"], expected)
        np.testing.assert_array_equal(x["interval"][..., 0], expected)
        np.testing.assert_array_equal(x["interval"][..., 1], expected)
        np.testing.assert_array_equal(x["improved"], [True, False])
        np.testing.assert_array_equal(x["internal"], [False, True])

    def test_direct_reselection_across_both_axes(self):
        self.answers[..., 0, 2, 0] = False
        self.answers[:, :4096, ..., 0, 0, 10] = False
        self.answers[:, 4096:, ..., 0, 2, 8] = False
        # A one-stream benefit passes the numerical threshold but has a zero lower bound.
        self.answers[0, 256:, ..., 0, 1, 0] = False
        x = metrics(self.answers, self.truth, self.kind)
        draws = np.random.default_rng(817902).integers(32, size=(4096, 32))
        share = (draws < 16).mean(1)
        expected = np.quantile(np.minimum(share, 1 - share), [0.025, 0.975])
        np.testing.assert_array_equal(x["delta"][:, -1], 0.5)
        np.testing.assert_array_equal(x["interval"][0, -1], expected)
        np.testing.assert_array_equal(x["interval"][1, -1], expected)
        self.assertEqual(x["delta"][0, 1], 1 / 32)
        self.assertEqual(x["interval"][0, 1, 0], 0)
        np.testing.assert_array_equal(x["improved"], [False, True])

    def test_thresholds_and_decoder_order(self):
        self.answers[..., 0, 2, 0] = False
        # Spread mistakes evenly among streams so every lower bound is positive.
        rows = np.arange(8192).reshape(32, 256).T.ravel()
        for model in range(2):
            for dist, decoder, n in (
                (0, 0, 65),
                (1, 0, 80),
                (2, 1, 327),
                (2, 3, 400),
                (2, 2, 500),
                (1, 12, 600),
            ):
                self.answers[model, :, :, :, 0, dist, decoder] = False
                self.answers[model, rows[: n + model], 0, 0, 0, dist, decoder] = True
        x = metrics(self.answers, self.truth, self.kind)
        np.testing.assert_array_equal(
            x["delta"][0] * 32768, [65, 80, 327, 400, 500, 600]
        )
        np.testing.assert_array_equal(x["internal"], [False, True])
        np.testing.assert_array_equal(x["improved"], [False, True])

    def test_reject_invalid_layout(self):
        with self.assertRaises(ValueError):
            metrics(self.answers[..., :19], self.truth, self.kind)
        with self.assertRaises(ValueError):
            metrics(self.answers, self.truth.astype(int), self.kind)
        with self.assertRaises(ValueError):
            metrics(self.answers, self.truth, self.kind + 1)
