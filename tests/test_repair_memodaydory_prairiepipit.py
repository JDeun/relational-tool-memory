import unittest

import numpy as np
import rtm_repair_memodaydory_prairiepipit as w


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

    def test_posterior_mix(self):
        base = np.array([[0.8, 0.2] + [0.0] * 14])
        t = np.array([[0.1, 0.9] + [0.0] * 14])
        h = np.array([0.52])
        ratio = 16 * (t * base).sum(1)
        wgt = w.weight(h, ratio)
        ref = (1 - wgt) * base + wgt * w.core.norm(base * t)
        np.testing.assert_allclose(
            w.core.norm(base * w.blend(t, h)), ref, rtol=0, atol=1.0e-14
        )
