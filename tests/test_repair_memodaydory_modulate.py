"""No live coordinates or outputs are needed to exercise the paired rules."""

import unittest

import numpy as np
from rtm_repair_memodaydory_modscore import evaluate, intervals
from rtm_repair_memodaydory_modulate import project, rules


class Modulation(unittest.TestCase):
    def test_threshold_and_doubled_margin(self):
        # Complete sign grid and exact dyadic comparisons, including both kinds of ties.
        u, v, p = np.meshgrid(
            np.arange(-4, 5, dtype=float),
            np.arange(-4, 5, dtype=float),
            np.arange(9) / 8,
            indexing="ij",
        )
        past, mean, hard, soft, twice, mod, mix = rules(u, v, p)
        eq = np.testing.assert_array_equal
        selected = np.where(p <= 0.5, u, v)
        eq(hard, selected > 0)
        eq(soft, (1 - p) * u + p * v > 0)
        eq(twice, selected > (u + v) / 4)
        eq(mod, (3 - 4 * p) * u + (4 * p - 1) * v > 0)
        for prediction in (past, hard, mean, soft, twice, mod, mix):
            eq(prediction[u == v], past[u == v])
        for prediction in (soft, mod, mix):
            eq(prediction[p == 0.5], mean[p == 0.5])
        eq(hard[p == 0.5], past[p == 0.5])
        eq(mod[p == 1], twice[p == 1])
        eq(mod[p == 0], twice[p == 0])
        self.assertTrue((mix != soft).any())

    def test_relabeling_and_equal_orientations(self):
        rng = np.random.default_rng(798)
        old = rng.choice([-1, 1], size=(6, 32))
        prob = rng.random((6, 3, 2, 2, 32))
        prob = np.concatenate((prob, prob), axis=3)
        scores = rng.standard_normal((7, 8, 4, 2)).astype(np.float32)
        first = project(scores, old, prob)
        second = project(scores[..., ::-1], -old, prob)
        np.testing.assert_array_equal(first["pred"], second["pred"])
        np.testing.assert_array_equal(
            first["pred"], project(scores, -old, prob)["pred"][..., ::-1, :]
        )
        prob[0, 1, 1, 2, 0] = np.nan
        with self.assertRaises(ValueError):
            project(scores, old, prob)
        prob[0, 1, 1, 2, 0] = 1.0
        with self.assertRaises(AssertionError):
            project(scores, old, prob)

    def test_synthetic_truth_and_recovery(self):
        n = 4
        constant = np.arange(8) % 2
        layout = np.arange(32).reshape(8, 4)
        flip = np.zeros((8, 2), int)
        # Site i uses physical row i. Every first conflict endpoint is affirmative.
        truth = np.ones((n, 2, 32), int)
        pred = np.zeros((7, 7, n, 3, 2, 4, 2, 32), bool)
        pred[..., 0, ::4] = True
        pred[..., 0, 1::4] = True
        pred[..., 2::8] = True
        pred[..., 3::8] = True
        pred[4, 6, ..., 0] = ~pred[4, 6, ..., 0]
        pred[2, 6, ..., 2] = ~pred[2, 6, ..., 2]
        raw = {"pred": pred, "index": np.arange(32)}
        result = evaluate(raw, truth, constant, flip, layout)
        np.testing.assert_array_equal(result["mean"][5, 6], 32.0)
        np.testing.assert_array_equal(result["typeDelta"][0, :, 0], 1.0)
        np.testing.assert_array_equal(result["typeDelta"][1, :, 1], 1.0)
        np.testing.assert_array_equal(result["ci"][:2], 1.0)
        np.testing.assert_array_equal(result["minCI"], 0.0)
        self.assertTrue(result["improved"])
        self.assertFalse(result["internal"])
        pred[0, 2, 0, 0, 1, 3, 0, 0] ^= True
        with self.assertRaises(AssertionError):
            evaluate(raw, truth, constant, flip, layout)

    def test_minimum_per_resample(self):
        x = np.ones((8, 5, 3))
        x[4, :, 0] = [0, 0, 0, 3, 3]
        x[5, :, 0] = 3 - x[4, :, 0]
        ci, minimum = intervals(x)
        self.assertEqual(ci.shape, (8, 3, 2))
        self.assertEqual(minimum.shape, (3, 2))
        self.assertTrue((minimum[0] <= 1).all())
        np.testing.assert_array_equal(minimum[1:], 1.0)
