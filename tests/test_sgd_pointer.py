"""Invented inputs for the shared span pointer. No benchmark files are read."""

import unittest

import numpy as np
import sgd_pointer as pointer
from sgd_source import Dialogue, Field

OPEN = Field("animal", "Which animal", False, ())
MENU = Field("hue", "Choose a hue", True, ("BLUE", "Red"))


class PointerTest(unittest.TestCase):
    def test_words_and_candidate_order(self):
        text = "🐦Mr. Fox’s 7:30 A/B 4.9 일-월."
        bounds = pointer.words(text)
        self.assertEqual(bounds[0], (1, 3))
        self.assertEqual(
            [text[a:b] for a, b in bounds],
            ["Mr", "Fox’s", "7:30", "A/B", "4.9", "일-월"],
        )
        d = Dialogue(
            (("USER", "blue, BLUE!"), ("SYSTEM", "ask?"), ("USER", "!?")), (MENU,)
        )
        first = ["", "dontcare", "blue", "red", "blue", "blue, blue", "blue"]
        self.assertEqual(pointer.candidates(d, 0, 0), first)
        self.assertEqual(pointer.candidates(d, 1, 0), first + ["ask"])
        with self.assertRaises(IndexError):
            pointer.candidates(d, 2, 0)
        long = Dialogue((("USER", "a b c d e f"),), (OPEN,))
        values = pointer.candidates(long, 0, 0)
        self.assertEqual(len(values), 22)
        self.assertIn("b c d e f", values)
        self.assertNotIn("a b c d e f", values)

    def test_public_prefix_and_latest_indices(self):
        d = Dialogue(
            (
                ("USER", "lion"),
                ("SYSTEM", "wrong"),
                ("USER", "new lynx"),
                ("SYSTEM", "future"),
            ),
            (OPEN, MENU),
        )
        x = np.zeros((4, 5, 5), dtype=np.float32)
        x[:2, 1:] = np.nan
        x[2:, 4:] = np.nan
        x[:, :, 4] = [[2, np.nan, np.nan, np.nan, np.nan]] * 2 + [
            [9, 10, 0, 5, np.nan]
        ] * 2
        beta = np.zeros(36)
        beta[-1] = 1
        self.assertEqual(pointer.predict(beta, [d], [x]), [[2, 4, 3, 5]])
        self.assertEqual(pointer.predict(beta, [d], [x], latest=True), [[2, 4, 6, 8]])
        self.assertEqual(pointer.candidates(d, 1, 0)[6], "lynx")
        self.assertEqual(pointer.candidates(d, 1, 1)[8], "lynx")
        cut = Dialogue(d.turns[:1], d.fields)
        self.assertEqual(pointer.predict(beta, [cut], [x[:2, :1]]), [[2, 4]])

    def test_base_visibility_and_ties(self):
        d = Dialogue((("USER", "blue"), ("USER", "?")), (MENU,))
        x = np.zeros((2, 1, 5), dtype=np.float32)
        beta = np.zeros(36)
        self.assertEqual(pointer.predict(beta, [d], [x]), [[0, 0]])
        beta[7] = 1
        self.assertEqual(pointer.predict(beta, [d], [x]), [[2, 2]])
        self.assertEqual(pointer.predict(beta, [d], [x], True), [[2, 0]])

    def test_training_weights(self):
        y = np.asarray([0, 1, 0, 1, 0, 0, 0, 0], dtype=bool)
        weights = pointer._weights(y, 3)
        np.testing.assert_allclose(
            weights, [0.25, 0.5, 0.25, 0.5, 0.125, 0.125, 0.125, 0.125]
        )
        np.testing.assert_allclose(pointer._weights(y, 0)[~y], 1 / 6)

    def test_fit_and_missing_gold(self):
        d = Dialogue((("USER", "find cat"),), (OPEN,))
        f = np.zeros((1, 2, 5), dtype=np.float32)
        f[0, 1, 4] = 1
        targets = [(frozenset({"cat", "puma"}),)]
        beta = pointer.fit([d], [targets], [f])
        moved = Dialogue((("USER", "lynx yes"),), (OPEN,))
        self.assertEqual(pointer.predict(beta, [moved], [f[:, ::-1]]), [[2]])
        none = pointer.fit([d], [[(frozenset(),)]], [f])
        self.assertEqual(pointer.predict(none, [moved], [f]), [[0]])
        unsupported = pointer.fit([d], [[(frozenset({"dog"}),)]], [f])
        np.testing.assert_array_equal(unsupported, np.zeros(36))
        with self.assertRaises(ValueError):
            pointer.predict(beta, [moved], [f[:, :1]])
        with self.assertRaises(ValueError):
            pointer.fit([d], [[]], [f])


if __name__ == "__main__":
    unittest.main()
