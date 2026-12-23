"""Synthetic condition readouts checked with sparse counts and primal fits."""

import unittest
from collections import Counter

import numpy as np
from rtm_repair_memostill_cross import scores


def _panel():
    rng = np.random.default_rng(8350)
    rows = rng.normal(size=(384, 9)).astype(np.float32)
    texts = ["".join(row) for row in rng.choice(list("aA한"), size=(384, 8))]
    texts[0:4] = ["aaaa", "AAAA", "한 글!", "aA"]
    texts[128:134] = ["aaaa", "AAAA", "한 글!", "☀aaaa☆", "????", ""]
    return rows[:128], rows[128:], texts, rng.permutation(128) % 8


def _sparse_counts(text):
    return Counter(
        text[i:j]
        for i in range(len(text))
        for j in range(i + 2, min(len(text), i + 4) + 1)
    )


def _primal(x, labels):
    train = x[:128]
    gram = train.T @ train + 0.1 * np.eye(x.shape[1])
    weight = np.linalg.solve(gram, train.T @ np.eye(8)[labels])
    return x[128:] @ weight


class StillCrossTest(unittest.TestCase):
    def test_primal_fit_with_sparse_character_counts(self):
        train, test, clauses, labels = _panel()
        result = scores(train, test, clauses, labels)
        self.assertEqual(result.shape, (256, 3, 8))
        self.assertEqual(result.dtype, np.float64)
        counters = [_sparse_counts(text) for text in clauses]
        vocab = list(dict.fromkeys(g for bag in counters[:128] for g in bag))
        char = np.array([[bag[g] for g in vocab] for bag in counters], float)
        char /= np.maximum(1, np.sqrt((char * char).sum(axis=1, keepdims=True)))
        x = np.vstack([train, test]).astype(float)
        x /= np.sqrt((x * x).sum(axis=1, keepdims=True))
        x -= x[:128].mean(axis=0)
        x /= np.sqrt((x * x).sum(axis=1, keepdims=True))
        concat = np.column_stack((x, char)) / np.sqrt(2.0)
        for j, feature in enumerate((concat, x, char)):
            np.testing.assert_allclose(
                result[:, j], _primal(feature, labels), atol=1e-11, rtol=0
            )
        self.assertFalse(np.allclose(result[0, 2], result[1, 2]))
        np.testing.assert_allclose(result[0, 2], result[3, 2], atol=1e-13)
        np.testing.assert_array_equal(result[4:6, 2], 0)

    def test_test_rows_cannot_change_transforms_or_each_other(self):
        train, test, clauses, labels = _panel()
        original = scores(train, test, clauses, labels)
        changed = test.copy()
        changed[1:] = -test[0]
        texts = clauses[:129] + ["☀aa☆"] * 255
        other = scores(train, changed, texts, labels)
        np.testing.assert_allclose(other[0], original[0], atol=1e-13)
        np.testing.assert_allclose(
            scores(train, changed, clauses, labels)[:, 2], original[:, 2]
        )
        np.testing.assert_allclose(
            scores(train, test, texts, labels)[:, 1], original[:, 1]
        )

    def test_rescaling_permutations_and_zero_vectors(self):
        train, test, clauses, labels = _panel()
        train[0] = test[0] = 0
        baseline = scores(train, test, clauses, labels)
        rng = np.random.default_rng(28651)
        first = rng.permutation(128)
        last = rng.permutation(256)
        texts = np.array(clauses)[np.r_[first, last + 128]]
        changed = scores(train[first] * 4, test[last] / 8, texts, labels[first])
        np.testing.assert_allclose(changed, baseline[last], atol=1e-11, rtol=0)
        blank = scores(train * 0, test * 0, [""] * 384, labels)
        np.testing.assert_array_equal(blank, 0)

    def test_invalid_shapes_values_and_labels(self):
        args = _panel()
        for i, bad in (
            (0, args[0].astype(float)),
            (0, args[0][:-1]),
            (1, args[1][:, 1:]),
            (1, args[1] + np.nan),
            (2, args[2][1:]),
            (2, [None] + args[2][1:]),
            (3, args[3] - 1),
            (3, args[3].astype(float)),
        ):
            values = list(args)
            values[i] = bad
            with self.assertRaises(ValueError):
                scores(*values)
