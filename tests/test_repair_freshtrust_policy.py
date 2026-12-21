import unittest

import numpy as np
import rtm_repair_freshtrust_policy as p


class NewSignals(unittest.TestCase):
    def test_signed(self):
        route = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        gram = np.tile(np.eye(4), (16, 4, 1, 1))
        r = np.ones((6, 12, 128))
        r[1] = -1
        b = np.ones(20)
        s = p.strength(gram, route, r, b)
        np.testing.assert_equal(s[0], -s[1])
        np.testing.assert_equal(s[4:6], -s[6:])
        self.assertTrue((s[4] > 0).all())
        with self.assertRaises(ValueError):
            p.strength(gram, np.zeros((128, 3)), r, b)

    def test_comparisons(self):
        self.assertEqual(len(set(p.METHODS)), 47)
        self.assertEqual(p.METHODS[32:35], ("learned", "legacyBoth", "legacyLate"))
        self.assertTrue(set(p.DIRECT).isdisjoint(p.EXTERNAL))
        self.assertNotIn(5, p.DIRECT)
