"""Synthetic exact-threshold, tie, quality and control tests for R7125."""

import unittest

import numpy as np
from rtm_repair_noisyaudit_counts import totals


class NoisyAuditCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(712501)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.vote = np.zeros((2, 4, 2, 2, 8, 18, 128), dtype=np.int8)
        self.state = np.zeros((4, 2, 2, 8, 16), dtype=np.int8)
        self.passed = np.ones(2, dtype=bool)

    def count(self):
        return totals(self.vote, self.state, self.index, self.passed)

    def test_all_ties_and_record_quality(self):
        self.state[:] = np.arange(4)[:, None, None, None, None]
        self.state[..., 1, :] = 8
        self.state[:, 0, :, 2] = 4
        self.state[:, 1, :, 2] = 6
        self.state[:, :, 0, 3] = 0
        self.state[:, :, 1, 3] = 1
        self.state[:, 0, :, 4] = 5
        self.state[:, 1, :, 4] = 7
        got = self.count()
        self.assertEqual(got["world"].shape, (2, 4, 2, 8, 18))
        self.assertEqual(got["mean"].shape, (5, 5, 2, 8, 18))
        self.assertEqual(got["delta"].shape, (5, 5, 2, 5))
        self.assertEqual(got["leave"].shape, (8, 5, 5, 2, 5))
        self.assertEqual(got["quality"].shape, (5, 5, 8, 3))
        np.testing.assert_array_equal(got["mean"], 0.5)
        np.testing.assert_array_equal(got["leave"], 0)
        np.testing.assert_allclose(got["quality"].sum(-1), 1)
        np.testing.assert_allclose(
            got["quality"][0, 2, :5],
            [
                [0.8, 0.2, 0],
                [0, 0, 1],
                [0.25, 0.25, 0.5],
                [0.8, 0.2, 0],
                [0.25, 0.25, 0.5],
            ],
        )
        np.testing.assert_allclose(got["quality"][4, 4, 0], [0.5, 0.5, 0])
        self.assertFalse(got["accepted"].any())

    def test_one_percent_is_inclusive(self):
        rows = np.flatnonzero((self.index[:, 1:] == 0).all(1))
        # In a 10%-mass world with a correct check, improve 32 ties to hits.
        # 0.1 * 0.8 * (32 / 128) * 0.5 = 0.01.
        self.vote[:, 1, :, 0, 7, 0, rows] = 1
        got = self.count()
        np.testing.assert_array_equal(got["delta"][0, 2], 0.01)
        np.testing.assert_array_equal(got["accepted"], np.ones((2, 5), bool))
        np.testing.assert_array_equal(got["both"], np.ones(5, bool))
        self.vote[0, 1, 1, 0, 7, 0, rows[0]] = 0
        got = self.count()
        np.testing.assert_array_equal(got["accepted"][0], False)
        np.testing.assert_array_equal(got["accepted"][1], True)
        np.testing.assert_array_equal(got["both"], False)
        self.passed[1] = False
        self.assertFalse(self.count()["accepted"].any())

    def test_concentrated_gain_and_reselection_of_controls(self):
        g, lng, _ = self.index.T
        self.vote[..., 7, 0, :] = self.truth * (g == 0)
        self.vote[..., 3, 0, :] = self.truth * (g == 0)
        self.vote[..., 5, 0, :] = self.truth * ((g == 1) & (lng == 0))
        self.vote[..., 7, 17, :] = self.truth * (g == 0)
        self.vote[..., 0, 13, :] = self.truth * ((g == 1) & (lng == 0))
        got = self.count()
        np.testing.assert_allclose(
            got["delta"][0, 2, 0], [1 / 16, 1 / 16, 0, 1 / 16, 0]
        )
        np.testing.assert_allclose(
            got["leave"][0, 0, 2, 0], [0, 0, -1 / 28, 0, -1 / 28]
        )
        # One deletion makes every apparent lift disappear.
        self.assertFalse(got["accepted"].any())

    def test_floating_reference_on_random_votes_and_states(self):
        self.vote[:] = self.rng.integers(-1, 2, self.vote.shape)
        self.state[:] = self.rng.integers(0, 9, self.state.shape)
        got = self.count()
        hit = np.where(self.vote == 0, 0.5, self.vote == self.truth)
        world = hit.mean(axis=(2, 6))
        np.testing.assert_array_equal(got["world"], world)
        labels = np.array(
            [list(s) for s in ("++", "--", "-+", "+-", "0+", "+0", "0-", "-0", "00")]
        )
        variants = labels[self.state]
        quality = np.stack([(variants == s).mean((1, 4, 5)) for s in "+-0"], -1)
        mixes = (
            (0.7, 0.1, 0.1, 0.1),
            (1, 0, 0, 0),
            (0.8, 0, 0.1, 0.1),
            (0.5, 0.3, 0.1, 0.1),
            (0, 0, 0.5, 0.5),
        )
        for i, mix in enumerate(mixes):
            for j, e in enumerate((0, 0.1, 0.2, 0.3, 0.5)):
                rates = np.average(world, axis=1, weights=mix)
                rates = np.average(rates, axis=1, weights=[1 - e, e])
                q = np.average(quality, axis=0, weights=mix)
                q = np.average(q, axis=0, weights=[1 - e, e])
                np.testing.assert_allclose(got["mean"][i, j], rates, atol=1e-14, rtol=0)
                np.testing.assert_allclose(got["quality"][i, j], q, atol=1e-14, rtol=0)

    def test_malformed_assignments(self):
        for item, value in ((self.index, 10), (self.vote, -2), (self.state, 9)):
            old = item.flat[0]
            item.flat[0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.count()
            item.flat[0] = old
        self.index[0, 1] ^= 1
        with self.assertRaises(ValueError):
            self.count()
