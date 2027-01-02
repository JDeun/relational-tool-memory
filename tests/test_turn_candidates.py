"""Candidate and visibility checks with invented turns only."""

import unittest

import numpy as np
from turn_candidates import FEATURES, Choice, D, features, slate, words
from turn_data import Field, Public

_FIELDS = (
    Field("origin", "Travel from this city", False, ("ignore",)),
    Field(
        "destination", "Travel to this city", True, ("Oslo", "Paris", "", "DontCare")
    ),
    Field("arrival_time", "Time of arrival", False, ()),
)


def dialogue(*turns):
    return Public("Transit", _FIELDS, turns)


class CandidateTest(unittest.TestCase):
    def test_word_boundaries(self):
        text = "Can't re-book Lee’s 4:30, 3.50 or 3/8?"
        self.assertEqual(
            [text[a:b] for a, b in words(text)],
            ["Can't", "re-book", "Lee’s", "4:30", "3.50", "or", "3/8"],
        )

    def test_flat_coordinates_and_order(self):
        d = dialogue(("SYSTEM", "Oslo?"), ("USER", "OSLO  now!"))
        self.assertEqual(
            slate(d, 0, 1),
            [
                Choice("oslo", "user", 1, 2),
                Choice("oslo now", "user", 1, 3),
                Choice("now", "user", 2, 3),
                Choice("oslo", "system", 0, 1),
                Choice("oslo", "schema", 0, 0),
                Choice("paris", "schema", 0, 0),
            ],
        )

    def test_limit_and_consecutive_users(self):
        d = dialogue(("SYSTEM", "Old"), ("USER", "No"), ("USER", "A b, c d e f"))
        pool = slate(d, 1, 0)
        self.assertEqual(len(pool), 20)
        self.assertEqual(pool[4], Choice("a b, c d e", "user", 0, 5))
        self.assertEqual(pool[-1], Choice("f", "user", 5, 6))
        self.assertTrue(all(c.source == "user" and c.hi - c.lo <= 5 for c in pool))

    def test_no_other_turns(self):
        pair = (("SYSTEM", "Which city?"), ("USER", "To Oslo!"))
        d = dialogue(*pair)
        other = dialogue(
            ("USER", "Paris"), *pair, ("SYSTEM", "Paris?"), ("USER", "Yes")
        )
        pool = slate(d, 0, 1)
        self.assertEqual(slate(other, 1, 1), pool)
        np.testing.assert_array_equal(
            features(d, 0, 1, pool), features(other, 1, 1, pool)
        )

    def test_features_follow_input_order(self):
        d = dialogue(
            ("SYSTEM", "Oslo?"), ("USER", "Actually from LIMA to Oslo at 4:30.")
        )
        pool = slate(d, 0, 1)
        x = features(d, 0, 1, pool)
        self.assertEqual(x.shape, (len(pool), D))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[::-1], features(d, 0, 1, pool[::-1]))
        oslo = dict(
            zip(FEATURES, x[pool.index(Choice("oslo", "schema", 0, 0))], strict=True)
        )
        self.assertTrue(oslo["user_mention"] and oslo["system_mention"])
        self.assertFalse(x[-1, FEATURES.index("user_mention")])
        self.assertTrue(
            x[
                pool.index(Choice("oslo", "user", 5, 6)),
                FEATURES.index("destination_match"),
            ]
        )
        for f, c, keys in (
            (
                0,
                Choice("lima", "user", 3, 4),
                ["all_caps", "origin_match", "correction"],
            ),
            (2, Choice("4:30", "user", 7, 8), ["time_match", "digit", "at"]),
        ):
            row = features(d, 0, f, [c])[0]
            self.assertTrue(all(row[FEATURES.index(k)] for k in keys))

    def test_reserved_and_empty(self):
        d = dialogue(("SYSTEM", "?!"), ("USER", "DontCare"))
        self.assertEqual(slate(d, 0, 0), [])
        self.assertEqual(features(d, 0, 0, []).shape, (0, D))
        with self.assertRaises(IndexError):
            slate(d, 1, 0)
