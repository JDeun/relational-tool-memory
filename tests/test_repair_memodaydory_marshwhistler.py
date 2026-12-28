import unittest

import numpy as np
import rtm_repair_memodaydory_marshwhistler as h


class Conflict(unittest.TestCase):
    def test_shift(self):
        w = np.array([0.2, 0.4, 0.3, 0.1])
        pi = np.full(4, 0.25)
        z = np.array([1.0, 0.25, 1.0, 1.0])
        key = h.anticipate(w, np.array([1.0, 1.0, 1.0, 1.0]))
        self.assertEqual(key, (1, 1.0))

        def step(mode):
            return h.decode(h.next_odds(h.encode(w), (z, pi, 0.2, key, mode)))

        ref = w * z
        ref /= ref.sum()
        np.testing.assert_allclose(step("plain"), 0.8 * ref + 0.2 * pi)
        np.testing.assert_allclose(step("total"), pi)
        ref[0] += 0.75 * ref[1]
        ref[1] *= 0.25
        np.testing.assert_allclose(step("memory"), 0.8 * ref + 0.2 * pi)

    def test_threshold(self):
        t = np.arange(3.0)
        self.assertFalse(h.contradict((1, 1.0), None))
        self.assertFalse(h.contradict((1, 1.0), [1.0, 0.5]))
        self.assertFalse(h.contradict((1, 0.9), [1.0, 0.01]))
        self.assertTrue(h.contradict((1, 1.1), [1.0, 0.5]))
        np.testing.assert_array_equal(h.next_odds(t, (None, None, None, None, None)), t)

    def test_start(self):
        self.assertEqual(h.world.paths()[0], (23, 25, 30))
        self.assertEqual(len(h.ARMS), 17)
