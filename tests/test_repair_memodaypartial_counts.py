"""Use artificial scores and histories to check all 29 paired comparisons."""

import unittest

import numpy as np
from rtm_repair_memodaypartial_counts import contexts


def example():
    rng = np.random.default_rng(1857)
    scores = rng.integers(-1, 2, (2, 24, 3, 3, 16, 16)).astype(np.float32)
    indices = rng.integers(9, size=(6, 2, 3, 2, 4, 32), dtype=np.uint8)
    truth = rng.choice([-1, 1], (2, 2, 32))
    labels = rng.random((16, 16, 2)) < 0.5
    return scores, indices, truth, labels


class PartialCounts(unittest.TestCase):
    def test_individual_answers(self):
        scores, indices, truth, labels = example()
        result = contexts(scores, indices, truth, labels)
        self.assertEqual(result.dtype, np.float64)
        expected = np.zeros((2, 3, 29, 2, 16))
        for h, r, twin, site in np.ndindex(2, 3, 2, 32):
            ctx = site % 16
            target = labels[ctx, :, int(truth[h, twin, site] < 0)]
            for j in range(29):
                arm = j if j < 24 else 0
                rule = 3 if j == 12 else max(0, j - 23)
                bank, source = divmod(int(indices[rule, h, r, twin, 1, site]), 3)
                predictions = scores[:, arm, bank, source, ctx] > 0
                expected[:, r, j, h, ctx] += (predictions == target).sum(-1) / 2
        np.testing.assert_array_equal(result, expected)

    def test_normalization_and_ties(self):
        scores, indices, truth, labels = example()
        scores.fill(0)
        labels.fill(False)
        scores[1] = 1
        result = contexts(scores, indices, truth, labels)
        np.testing.assert_array_equal(result[0].sum(-1), 512)
        np.testing.assert_array_equal(result[1], 0)

    def test_invalid(self):
        for i, invalid in enumerate((np.nan, 9, 0, 2)):
            with self.subTest(field=i), self.assertRaises(ValueError):
                args = list(example())
                if i == 3:
                    args[i] = args[i].astype(np.uint8)
                args[i].flat[0] = invalid
                contexts(*args)
        scores, indices, truth, labels = example()
        with self.assertRaises(ValueError):
            contexts(scores.astype(float), indices, truth, labels)
        with self.assertRaises(ValueError):
            contexts(scores, indices.astype(np.int8), truth, labels)
