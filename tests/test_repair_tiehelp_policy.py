import unittest

import numpy as np
import rtm_repair_tiehelp_policy as s


class Select(unittest.TestCase):
    def test_visible(self):
        a = "A\nB\nRequest: `a` -> `b`"
        np.testing.assert_array_equal(s.literals([(a, a)]), [["a", "b"]])
        with self.assertRaises(ValueError):
            s.literals([(a, a + " `c`")])

    def test_budgets(self):
        route = np.zeros((5, 2), dtype=int)
        values = np.tri(5, 4, k=-1).T
        fake = {"choice": -np.ones((2, 6, 11, 5)), "shared": np.ones((2, 5))}
        gates, c = s.selective("new", values, np.ones((16, 4)), route, fake)
        np.testing.assert_array_equal(gates.sum(-1), [1, 2])
        np.testing.assert_array_equal(c[0, 0, 1], [-1, 1, 1, 1, 1])
        np.testing.assert_array_equal(c[1, 1, 1], [-1, -1, 1, 1, 1])
        np.testing.assert_array_equal(c[:, 0, 0], [[0, 1, 1, 1, 1]] * 2)
        with self.assertRaises(ValueError):
            s.selective("new", values, np.ones((16, 4)), np.zeros((5, 3), int), fake)

    def test_weights(self):
        idx = np.array(list(np.ndindex(8, 2, 2, 2)))
        history = np.array([("acbd", "ac" if row[2] else "acbdXYZ") for row in idx])
        labels = 1 - 2 * idx[:, 2]
        w = s.weights(history, labels, idx)
        np.testing.assert_array_equal(w[:, 0], 4)
        np.testing.assert_array_equal(w, s.weights(history, -labels, idx))
        np.testing.assert_array_equal(
            s.weights(history, labels * (1 - 2 * idx[:, 3]), idx), 0
        )
