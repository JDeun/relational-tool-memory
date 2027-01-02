import unittest

import numpy as np
import rtm_repair_ruleprobe_programs as p


class Programs(unittest.TestCase):
    x = "11 22 33|44 55 66|77 88 99"

    def test_table(self):
        v = p.predict(self.x)
        self.assertEqual(v.shape, (120,))
        self.assertEqual(v[0], 11044077)
        self.assertEqual(v[60], 11022033)
        self.assertEqual(v[12], v[0])
        with self.assertRaises(ValueError):
            p.predict("10 20")
        with self.assertRaises(ValueError):
            p.pack("99")

    def test_ties_and_missing(self):
        pairs = np.array([[0, 12], [12, 0]])
        a = np.array([[1, 1], [-1, -1]])
        y = "011 044 077"
        q = [(self.x, y), (self.x, "012 013 014")]
        for z in (None, self.x):
            v, n = p.evidence(pairs, a, z, [y, y], q)
            self.assertEqual(n, 2)
            np.testing.assert_array_equal(p.combine(v, a), [0, 0])
            np.testing.assert_array_equal(v[0].sum(0), [10, 10])

    def test_input_swap_invariance(self):
        h = np.array([[[self.x, "011 044 077"], [self.x, "033 066 099"]]] * 2)
        pair, _ = p.discover(h)
        self.assertGreater(len(pair), 2)
        costs = p.conflicts(pair, [self.x, "22 11 33|55 66 44|99 88 77"])
        self.assertGreater(costs[0], costs[1])
        for flip in [1, -1]:
            r, s = p.discover(h[:, ::flip])
            v, n = p.evidence(r, s, None, None, [(self.x, "011 044 077")])
            self.assertEqual(n, len(pair))
            np.testing.assert_allclose(p.combine(v, np.array([[flip, flip]])), [0.75])
        with self.assertRaises(ValueError):
            p.discover(h[:, 0])
