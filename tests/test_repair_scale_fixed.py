"""Synthetic checks of the fixed 12-check baseline under new directions."""

import unittest
from math import comb

import numpy as np
from rtm_repair_scale_fixed import baseline


class RepairScaleFixedTest(unittest.TestCase):
    def test_binomial_reference_and_shape(self):
        rng = np.random.default_rng(6200)
        world = rng.integers(2, size=(3, 128))
        world[:, :12] = [[1], [0], [1]]
        p = rng.random((2, 2, 2))
        suffix = rng.random((2, 2, 2, 13, 2))
        original = [x.copy() for x in (world, p, suffix)]
        got = baseline(world, p, suffix)
        self.assertEqual(got.shape, (3, 128, 2, 2, 3))
        self.assertEqual(got.dtype, np.float64)
        expected = np.empty_like(got)
        expected[:, :12] = (0.1, 1.0, 0.14)
        for s, seed, model in np.ndindex(len(world), 2, 2):
            a = p[world[s, 0], seed, model]
            for t in range(12, 128):
                by_count = suffix[world[s, t], seed, model]
                error, buy = sum(
                    comb(12, k) * a**k * (1 - a) ** (12 - k) * by_count[k]
                    for k in range(13)
                )
                expected[s, t, seed, model] = (error, buy, error + buy / 25)
        np.testing.assert_allclose(got, expected, atol=1e-14, rtol=0)
        for x, before in zip((world, p, suffix), original, strict=True):
            np.testing.assert_array_equal(x, before)

    def test_prefix_not_reset_at_flips(self):
        world = np.zeros((2, 128), dtype=bool)
        world[0, 12:95] = True
        world[1] = ~world[0]
        p = np.zeros((2, 2, 2))
        p[1] = 1
        suffix = np.zeros((2, 2, 2, 13, 2))
        suffix[..., 12, 0] = 1
        suffix[1, ..., 1] = 1
        actual = baseline(world, p, suffix)
        for s in range(2):
            np.testing.assert_array_equal(actual[s, 12:, ..., 0], s)
            for t in (11, 12, 94, 95, 127):
                expected = (
                    (0.1, 1, 0.14)
                    if t < 12
                    else (s, int(world[s, t]), s + 0.04 * world[s, t])
                )
                np.testing.assert_allclose(
                    actual[s, t], np.broadcast_to(expected, (2, 2, 3))
                )

    def test_interior_count_and_seed_order(self):
        world = np.zeros((1, 128), dtype=np.uint8)
        p = np.full((2, 2, 2), 0.5)
        suffix = np.zeros((2, 2, 2, 13, 2))
        suffix[0, 1, 0, 6] = (1, 1)
        got = baseline(world, p, suffix)
        self.assertAlmostEqual(got[0, 12, 1, 0, 2], 1.04 * 924 / 4096)
        np.testing.assert_array_equal(got[0, 12:, 0, 1], 0)

    def test_invalid_inputs(self):
        w = np.zeros((1, 128), dtype=int)
        early = w.copy()
        early[0, 11] = 1
        p = np.ones((2, 2, 2))
        suffix = np.ones((2, 2, 2, 13, 2))
        for args in (
            (w[:, 1:], p, suffix),
            (w[0], p, suffix),
            (w[:0], p, suffix),
            (early, p, suffix),
            (w + 2, p, suffix),
            (w, p[0], suffix),
            (w, p * 1.001, suffix),
            (w, p * np.nan, suffix),
            (w, p, suffix[..., 1:, :]),
            (w, p, suffix * np.inf),
            (w, p, -suffix),
        ):
            with self.assertRaises(ValueError):
                baseline(*args)
