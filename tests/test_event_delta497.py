"""Exact arithmetic checks using only synthetic keys and classes."""

import unittest
from fractions import Fraction as F
from itertools import product

from rtm_event_delta497 import dual, external, read, state


class TestEventDelta(unittest.TestCase):
    def test_half_step_shared_rows_and_negative_correction(self):
        key = ("a", "b")
        writes = [(key, 2), (("b", "c"), 0)]
        W = state(writes)
        self.assertEqual(W["a"], (0, 0, F(1, 4), 0))
        self.assertEqual(W["b"], (F(1, 4), 0, F(3, 16), 0))
        self.assertEqual(W["c"], (F(1, 4), 0, -F(1, 16), 0))
        self.assertEqual(read(("c", "b"), W), (F(1, 2), 0, F(1, 8), 0))
        self.assertEqual(dual(writes)[1], (("b", "c"), W["c"]))

    def test_exact_duality_over_repeated_and_partial_overlaps(self):
        keys = [("a",), ("b", "a"), ("b", "c", "d")]
        for history in product(product(keys, range(4)), repeat=2):
            writes = list(history) + [(("c", "a"), 3)]
            W = state(writes)
            terms = dual(writes)
            for query in keys + [("c", "a", "d", "unseen")]:
                direct = external(query, terms)
                self.assertEqual(read(query, W), direct)
                self.assertTrue(
                    all(isinstance(v, F) for v in (*direct, *read(query, W)))
                )

    def test_correct_nonfinal_write_undo_and_reapply(self):
        original = [(("x",), 0), (("x", "y"), 1), (("y", "z"), 2), (("z",), 1)]
        corrected = original.copy()
        corrected[1] = (original[1][0], 3)
        before = state(original)
        after = state(corrected)
        self.assertNotEqual(before["z"], after["z"])
        # A local substitution leaves stale coefficients on later overlapping keys.
        stale = dual(original)
        stale[1] = dual(corrected[:2])[1]
        self.assertNotEqual(external(("z",), stale), after["z"])
        edits = original.copy()
        for target, expected in (
            (corrected, after),
            (original, before),
            (corrected, after),
        ):
            edits[1] = target[1]
            self.assertEqual(state(edits), expected)
            self.assertEqual(
                external(("x", "z"), dual(edits)), read(("x", "z"), expected)
            )

    def test_equal_rows_stay_independent_and_unseen_is_zero(self):
        writes = [(("left",), 1), (("right",), 1)]
        W = state(writes)
        self.assertEqual(W["left"], W["right"])
        edited = writes + [(("left",), 0)]
        after = state(edited)
        self.assertEqual(W["right"], after["right"])
        self.assertNotEqual(after["left"], after["right"])
        self.assertEqual(read(("right", "new"), after), W["right"])
        self.assertEqual(external(("right", "new"), dual(edited)), W["right"])
        self.assertEqual(read(("new",), after), (0, 0, 0, 0))
        self.assertNotIn("new", after)
        self.assertEqual(read(("a",), state([])), external(("a",), dual([])))

    def test_invalid_keys_and_classes(self):
        for func in (state, dual):
            for key in ((), ("x", "x"), ("x", 7), "x"):
                with self.assertRaises(ValueError):
                    func([(key, 1)])
            for label in (-1, 4, True, 2.0):
                with self.assertRaises(ValueError):
                    func([(("a",), label)])
