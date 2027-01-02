"""Paired rotation, amortized prefix ordering and response parity."""

import unittest

import numpy as np
import rtm_repair_memodayspanmatch_measure as m
from rtm_repair_memodayspanmatch_score import grade


class MatchTest(unittest.TestCase):
    def test_latin_blocks(self):
        for block in m.schedule().reshape(4, 6, 6):
            expected = np.tile(np.arange(6), (6, 1))
            np.testing.assert_array_equal(np.sort(block), expected)
            np.testing.assert_array_equal(np.sort(block.T), expected)

    def test_affine(self):
        rng = np.random.default_rng(9220)
        x = rng.normal(size=(2, 2048))
        loc = rng.normal(size=x.shape)
        sd = rng.uniform(0.1, 1, size=x.shape)
        w = rng.normal(size=x.shape)
        b = rng.normal(size=2)
        w1, w2, bias = m.fold(loc, sd, w, b)
        expected = (((x - loc) / sd) * w).sum(1) + b
        actual = (x[:, :1024] * w1).sum(1) + (x[:, 1024:] * w2).sum(1) + bias
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)

    def test_faster_and_dominates(self):
        p = m.span.read(9210)
        scores = p["scores"][:, [0, 1, 4, 5, 5, 6]].copy()
        wall = np.full((24, 6, 3), 1000000, np.int64)
        wall[:, 4] = 700000
        raw = {
            "scores": scores,
            "wall": wall,
            "cpu": wall,
            "drift": np.zeros_like(wall),
            "changes": np.zeros_like(wall),
        }

        def score():
            return grade(raw, p, m.span.pairing()[1])

        self.assertTrue(score()["faster"])
        self.assertTrue(score()["dominates"])
        wall[:, 3] += 1
        self.assertFalse(score()["dominates"])
        raw["drift"][0, 0, 0] = 1
        self.assertFalse(score()["faster"])
        raw["drift"].fill(0)
        scores[2, 0, 0, 0, 0] += 1e-7
        self.assertFalse(score()["stable"])
