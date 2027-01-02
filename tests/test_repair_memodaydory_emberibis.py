import unittest

import numpy as np
import rtm_repair_memodaydory_emberibis as w


class Odds(unittest.TestCase):
    def test_once(self):
        c = np.array([0.0, 0.2, 0.5, 0.7, 1.0])
        a = np.linspace(0.2, 2, 5)
        b = a[::-1]
        np.testing.assert_allclose(w.weight(w.weight(c, a), b / a), w.weight(c, b))
        self.assertFalse(np.allclose(w.weight(w.weight(c, b), b), w.weight(c, b)))

    def test_design(self):
        self.assertEqual(len(set(w.paths())), 12)
        self.assertTrue(all(len(set(t)) == 3 and min(t) >= 23 for t in w.paths()))
