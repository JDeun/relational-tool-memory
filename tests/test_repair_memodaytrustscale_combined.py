"""Synthetic confidence, score and paired comparison boundaries."""

import unittest

import numpy as np
import rtm_repair_memodaytrustscale_counts as slow
from rtm_repair_memodaytrustscale_compare import compare
from rtm_repair_memodaytrustscale_policy import choose
from rtm_repair_memodaytrustscale_score import evaluate, masks


class Strength(unittest.TestCase):
    def test_choose(self):
        rng = np.random.default_rng(11)
        old = rng.choice([-1, 1], (7, 32))
        shape = (7, 3, 2, 4, 32)
        q = rng.integers(17, size=shape) / 16
        p = rng.random(shape)
        primary = rng.integers(9, size=shape, dtype=np.uint8)
        got = choose(old, p, q, primary)
        np.testing.assert_array_equal(got, slow.routes(old, p, q, primary), strict=True)
        np.testing.assert_array_equal(got[0] % 9 + got[5] % 9, 8)
        p[0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            choose(old, p, q, primary)

    def test_counts(self):
        rng = np.random.default_rng(42)
        grid = rng.standard_normal((2, 7, 3, 9, 16, 16), dtype=np.float32)
        route = rng.integers(27, size=(6, 11, 3, 2, 4, 32), dtype=np.uint8)
        route[..., 2:, :] = route[..., :2, :]
        truth = rng.choice([-1, 1], (11, 2, 32))
        labels = rng.integers(2, size=(16, 16, 2))
        fast, g = evaluate(grid, route, truth, labels)
        np.testing.assert_array_equal(fast, slow.contexts(grid, route, truth, labels))
        np.testing.assert_allclose(fast.mean(-2).sum(-1), g.sum(-1), atol=1e-12, rtol=0)
        route[..., 2, 0] = (route[..., 2, 0] + 1) % 27
        with self.assertRaises(ValueError):
            evaluate(grid, route, truth, labels)

    def test_gates(self):
        gain = np.full((2, 2, 3, 12), 8.0)
        ci = np.ones((*gain.shape, 2))
        for flag in masks(gain, ci).values():
            self.assertTrue(flag.all())
        ci[0, 0, 1, 8, 0] = 0
        gain[0, 1, 0, 6] = 7.9
        gain[1, 1, 2, 9] = -1.1
        result = masks(gain, ci)
        self.assertFalse(result["beatsFixed"][0, 0])
        self.assertTrue(result["direct"][0, 1])
        self.assertFalse(result["internal"][0, 1])
        self.assertFalse(result["benefitsFromMix"][1, 1])

    def test_pairing(self):
        new = np.ones((2, 3, 12, 3, 16))
        old = np.ones((2, 3, 29, 3, 16))
        old[:, :, 14] = 0
        result = compare(new, old)
        self.assertTrue(result["vsGraded"].all())
        self.assertFalse(result["vsAll"].any())
        new[0, 0, 10, 0, 0] = 0
        with self.assertRaises(AssertionError):
            compare(new, old)
