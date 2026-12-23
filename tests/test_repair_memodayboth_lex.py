"""Independent toy checks for the selected-clause lexical baseline."""

import math
import unittest

import numpy as np
from rtm_repair_memodayboth_lex import features, margins

A = "Requested Region GO! Other Region waits. When?\nDiscard me."
B = "Other Region waits. Requested Region stops. What time?"
C = "다른 지역은 대기. 대상 지역은 출발! 며칠 걸리나요?"
D = "대상 지역은 대기. 다른 지역은 출발! 언제 오나요?"


class LexicalControlTest(unittest.TestCase):
    def test_selection_and_normalization(self):
        alternate = "Other Region changes. Requested Region\t   go! How?\nCue."
        self.assertEqual(features(A), features(alternate))
        x = features(A)
        self.assertAlmostEqual(sum(v * v for v in x.values()), 1)
        self.assertEqual({len(key) for key in x}, {2, 3, 4})
        for gram in (" r", " go!", "o! ", "! "):
            self.assertIn(gram, x)
        self.assertNotIn("wa", x)
        self.assertIn(" 출발!", features(C))
        self.assertNotIn("대기", features(C))

    def test_repeated_ngrams_and_casefold(self):
        row = features("Requested Region ßß. Other Region empty. Where?")
        self.assertAlmostEqual(row["ss"] / row["ssss"], 3)
        self.assertAlmostEqual(row["sss"] / row["ssss"], 2)

    def test_invalid_composition(self):
        for text in (
            "",
            "Requested Region. Other Region.",
            "Requested Region. Other Region. Other. Question?",
            "A! B? Requested Region?",
            "Requested Region! Requested Region? Why?",
            "Other Region.\nRequested Region. When?",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                features(text)

    def test_dense_primal_agrees(self):
        train, test = [A, A, C, D], [D, B, C]
        keys = sorted({k for s in train + test for k in features(s)})
        rows = np.array([[features(s).get(k, 0) for k in keys] for s in train + test])
        rows -= rows[: len(train)].mean(axis=0)
        x, z = rows[: len(train)], rows[len(train) :]
        y = np.array([1, 1, -1, 1])
        beta = np.linalg.solve(x.T @ x + np.eye(len(keys)), x.T @ (y - y.mean()))
        result = margins(train, y, test)
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(result.shape, (3,))
        np.testing.assert_allclose(result, z @ beta + y.mean(), atol=1e-12, rtol=0)
        self.assertAlmostEqual(margins(train, y, [B])[0], result[1])

    def test_intercept_and_invalid_labels(self):
        np.testing.assert_array_equal(margins([A, B], [3, 3], [C, D]), [3, 3])
        self.assertEqual(margins([A], [-1], []).shape, (0,))
        for train, y in (([], []), ([A], []), ([A], [math.nan]), ([A], [[1]])):
            with self.assertRaises(ValueError):
                margins(train, y, [B])
