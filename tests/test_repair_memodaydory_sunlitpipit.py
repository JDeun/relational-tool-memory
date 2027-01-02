import unittest

import numpy as np
import rtm_repair_memodaydory_sunlitpipit as h


class Share(unittest.TestCase):
    def test_contrast(self):
        p = np.array([0.1, 0.5, 0.2, 0.2])
        z = np.array([1.0, 2.0, 0.5, 1.0])
        k = h.anticipate(p, z)
        self.assertEqual(k[0], 1)
        self.assertAlmostEqual(k[1], 2 / 1.4)
        self.assertTrue(h.contradict(k, np.ones(4), p))
        self.assertFalse(h.contradict(k, z, p))
        self.assertFalse(h.contradict(h.anticipate(p, z, True), np.ones(4), p, True))

    def test_mixture(self):
        w = np.full(4, 0.25)
        z = np.ones(4)
        key = (2, 1.2)
        before = h.encode(w)
        post = h.decode(h.next_odds(before, (z, w, 0.2, key, "memory")))
        np.testing.assert_allclose(post, [0.4, 0.25, 0.10, 0.25])
        self.assertEqual(len(h.ARMS), 19)
