import unittest

import numpy as np
from rtm_lib_rank import fit, names, query


def versions(*snapshots):
    return [frozenset(items) for items in snapshots]


class LibraryRanking(unittest.TestCase):
    def test_shape_and_seen_information(self):
        train = {"b": versions("a", "ab", "a", "ab"), "a": versions("c")}
        state = fit(train)
        self.assertEqual(names(state), ("a", "b", "c"))
        x, r, d = query(state, versions("a", "aq"))
        self.assertEqual(x.shape, (3, 8))
        self.assertEqual(r.shape, (3, 12))
        self.assertEqual(
            set(d),
            {"popular", "introduced", "neighbors", "transition", "common", "window"},
        )
        for scores in (x, r, *d.values()):
            self.assertEqual(scores.dtype, np.float64)
            self.assertTrue(np.isfinite(scores).all())
        for scores in d.values():
            self.assertEqual(scores.shape, (3,))
        np.testing.assert_allclose(x[1], [0.5, 0.5, 0.25, 0.5, 0.0, 1.0, 0.5, 0.5])
        # The query-only UUID changes neither vocabulary nor the known features.
        u, v, _ = query(state, versions("a", "a"))
        np.testing.assert_array_equal(u, x)
        np.testing.assert_array_equal(v, r)

    def test_first_arrival_hazard_and_recurrence(self):
        state = fit({"p": versions("a", "a", "ab", "a", "ab")})
        x, r, d = query(state, versions("a"))
        # Two eligible exposures to a before b. Its return does not count.
        self.assertAlmostEqual(d["transition"][1], 0.5)
        self.assertAlmostEqual(r[1, 8], 0.5)
        self.assertAlmostEqual(x[1, 7], 1.0)
        self.assertAlmostEqual(r[1, 11], 0.0)

    def test_recent_add_drop_and_window(self):
        state = fit({"p": versions("a", "b", "bc")})
        _, r, d = query(state, versions("a", "b"))
        np.testing.assert_allclose(r[2, 9:12], [1.0, 1.0, 1.0])
        self.assertAlmostEqual(d["window"][2], 2.0 / 3)
        self.assertAlmostEqual(d["transition"][2], 1.0)
        self.assertAlmostEqual(d["common"][2], 1.0)

    def test_length_does_not_change_project_support(self):
        state = fit(
            {"first": versions("a", "ab"), "second": versions("a", "a", "a", "a", "a")}
        )
        x, _, d = query(state, versions("a"))
        self.assertAlmostEqual(x[1, 0], 0.5)
        self.assertAlmostEqual(d["transition"][1], 0.5)
        # Per-project cosine similarity squared to a weights first by 4/5.
        self.assertAlmostEqual(d["neighbors"][1], 4.0 / 9)
        self.assertAlmostEqual(d["common"][1], 1 / np.sqrt(3))
        self.assertAlmostEqual(x[1, 4], 0.5)

    def test_simultaneous_first_arrival(self):
        state = fit({"t": versions("a", "abc")})
        _, r, _ = query(state, versions("a", "ab"))
        self.assertAlmostEqual(r[2, 6], 1.0)
        self.assertAlmostEqual(r[2, 9], 0.0)

    def test_empty_and_independent_reads(self):
        state = fit({"p": versions("a"), "q": versions("")})
        for history in ([], versions("unknown"), versions("")):
            x, r, d = query(state, history)
            np.testing.assert_array_equal(r, np.zeros((1, 12)))
            d["popular"][0] = 0.0
            x[0, 0] = -1.0
            self.assertEqual(query(state, history)[0][0, 0], 0.5)
        self.assertEqual(query(fit({"p": versions("")}), [])[1].shape, (0, 12))
        for training in ({}, {"p": []}):
            with self.assertRaises(ValueError):
                fit(training)
