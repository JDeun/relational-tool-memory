"""Synthetic checks of the split writer and its registered controls."""

import unittest

import numpy as np
from rtm_repair_memodaycausesplit_decisions import accuracy, masks, paths


def example():
    rng = np.random.default_rng(963301)
    original = rng.normal(size=(24, 3, 3, 16, 16)).astype(np.float32)
    common = rng.normal(size=(3, 6, 16, 16)).astype(np.float32)
    prob = np.resize([0.0, 0.42, 0.5, 0.97, 1.0], (16, 16))
    return original, common, prob


class Separation(unittest.TestCase):
    def test_readers(self):
        original, common, p = example()
        prev = original.copy()
        scores = paths(original, common, p)
        eq = np.testing.assert_array_equal
        eq(original, prev)
        self.assertEqual(scores.shape, original.shape)
        self.assertEqual(scores.dtype, np.float32)
        keys = [0, 3, 4, 5, 6, 7]
        baseline = np.repeat(common.swapaxes(0, 1)[:, :, None], 3, axis=2)
        baseline[:, :, 1] = original[keys, :, 1]
        expected = np.where(p < 0.5, baseline, original[keys])
        eq(scores[keys], expected)
        eq(scores[1], baseline[0])
        eq(scores[2], original[2])
        eq(scores[8], np.where(p >= 0.5, original[0], original[2]))
        eq(scores[9], original[0])
        for bank in range(3):
            eq(scores[10, bank], expected[0, 2])
            eq(scores[11, bank], expected[0, (1 - bank) % 3])
            eq(scores[12, bank], expected[0, 2])
            eq(scores[13, bank], expected[0, bank, ::-1])
            eq(scores[22, bank], baseline[0, 2])
        eq(scores[14:20], original[14:20])
        eq(scores[20:22], original[3:5])
        eq(scores[23], (p * original[0] + (1 - p) * baseline[0]).astype(np.float32))

    def test_accuracy(self):
        labels = np.zeros((16, 16, 2), bool)
        labels[:8, :, 0] = True
        labels[:, ::2] = ~labels[:, ::2]
        p = np.full((2, 16, 16), 0.5)
        p[0, 8:12] = 0.3
        p[1, :4] = 0.4
        np.testing.assert_array_equal(
            accuracy(p, labels), [[0.75, 1.0, 0.5], [0.25, 0.0, 0.5]]
        )

    def test_masks(self):
        gain = np.full((2, 2, 24), 8.0)
        gain[:, 1] = -1.0
        ci = np.ones((2, 2, 24, 2))
        ok = masks(gain, ci, True)
        self.assertEqual(set(ok), {"superior", "improved", "separated", "direct"})
        self.assertTrue(all(row.all() for row in ok.values()))
        self.assertFalse(any(row.any() for row in masks(gain, ci, False).values()))
        gain[0, 0, [1, 8, 9]] = 1.0
        gain[1, 0, 1] = 0.99
        gain[0, 1, 4] = -1.01
        ci[1, 0, 14, 0] = 0.0
        out = masks(gain, ci, np.asarray(True))
        np.testing.assert_array_equal(out["separated"], [True, False])
        np.testing.assert_array_equal(out["improved"], [True, False])
        np.testing.assert_array_equal(out["direct"], [False, True])
        self.assertFalse(out["superior"].any())
        ci[0, 0, 8, 0] = 0.0
        self.assertFalse(masks(gain, ci, True)["separated"].any())
        ci[0, 0, 8, 0] = 1.0
        gain[0, 1, 9] = -1.01
        self.assertFalse(masks(gain, ci, True)["separated"].any())

    def test_invalid(self):
        original, common, p = example()
        with self.assertRaises(ValueError):
            paths(original, common[:, :5], p)
        with self.assertRaises(ValueError):
            paths(original, common, p.astype(np.float32))
        for bad in (-0.001, np.nan, np.inf, 1.001):
            p[0, 0] = bad
            with self.assertRaises(ValueError):
                paths(original, common, p)
            with self.assertRaises(ValueError):
                accuracy(np.stack((p, p)), np.zeros((16, 16, 2)))
