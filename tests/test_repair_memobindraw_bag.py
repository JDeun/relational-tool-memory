"""Synthetic word-count and character-trigram controls for directive pairs."""

import unittest

import numpy as np
from rtm_repair_memobindraw_bag import direct

TRAIN = (
    "Now use notes. Then skip notes.",
    "Then use notes. Now skip notes.",
    "Then skip notes. Now use notes.",
    "Now skip notes. Then use notes.",
)
LABELS = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)])


class TestBindBag(unittest.TestCase):
    def test_two_independent_primal_fits(self):
        test = ("Now USE notes notes. Then discard notes.", "Skip notes. Use notes.")
        got = direct(TRAIN, LABELS, test)
        self.assertEqual(got.shape, (2, 2, 2))
        self.assertEqual(got.dtype, np.float64)
        for method in range(2):
            # A separate dense implementation uses a union basis and a primal solve.
            features = []
            for text in TRAIN + test:
                for part in text[:-1].lower().split(". "):
                    if method:
                        features.append([part[j : j + 3] for j in range(len(part) - 2)])
                    else:
                        features.append(part.split())
            vocab = sorted(set().union(*features))
            rows = np.array(
                [[tokens.count(v) for v in vocab] for tokens in features], float
            )
            rows /= np.linalg.norm(rows, axis=1, keepdims=True)
            contrast = rows[::2] - rows[1::2]
            x = contrast[:4]
            w = np.linalg.solve(x.T @ x + 0.01 * np.eye(len(vocab)), x.T @ LABELS)
            np.testing.assert_allclose(got[:, method], contrast[4:] @ w, atol=1e-12)

    def test_swapping_negates_and_case_punctuation_do_not_matter(self):
        test = (
            "NOW, use notes. Then skip notes.",
            "Then skip notes. now use notes.",
            "Now use notes. Then skip notes.",
            "NOW use notes. now use notes.",
        )
        y = direct(TRAIN, LABELS, test)
        np.testing.assert_array_equal(y[0], y[2])
        np.testing.assert_array_equal(y[0], -y[1])
        np.testing.assert_array_equal(y[3], 0)
        self.assertTrue((y[0] > 0).all())

    def test_unknown_features_count_toward_norm_without_leakage(self):
        train = ["abc. xyz."]
        labels = np.array([[1, -1]])
        test = ["abc. def.", "abc mno. def.", "가나다. 라마바."]
        y = direct(train, labels, test)
        # abc mno has two words and five distinct trigrams, just abc is known.
        expected = np.array([1 / np.sqrt(2), 1 / np.sqrt(5)]) / 2.01
        np.testing.assert_allclose(y[1, :, 0], expected)
        np.testing.assert_array_equal(y[2], 0)
        np.testing.assert_array_equal(y[1], direct(train, labels, test[1:2])[0])
        np.testing.assert_array_equal(y[::-1], direct(train, labels, test[::-1]))

    def test_unicode_and_no_cross_clause_ngrams(self):
        train = ["Jetzt Straße. Damals Zettel.", "이번 건. 지난 건."]
        labels = np.array([[1, 1], [1, -1]])
        y = direct(
            train, labels, ["Jetzt STRASSE. Damals Zettel.", "지난 건. 이번 건."]
        )
        self.assertTrue((y[0] > 0).all())
        self.assertTrue((y[1, :, 0] < 0).all())
        self.assertTrue((y[1, :, 1] > 0).all())

    def test_invalid(self):
        for test in (
            [],
            TRAIN[0],
            [None],
            ["Just one."],
            ["Now. Then. Last."],
            ["!!!. Then skip."],
            ["... . !!!."],
            ["ok. More."],
        ):
            with self.subTest(test=test), self.assertRaises((ValueError, TypeError)):
                direct(TRAIN, LABELS, test)
        for labels in (LABELS[:3], LABELS[:, 0], LABELS.astype(float), LABELS * 0):
            with self.assertRaises(ValueError):
                direct(TRAIN, labels, TRAIN)
