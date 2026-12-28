import unittest

import numpy as np
import rtm_repair_memodaydory_moonwren as h


class Gate(unittest.TestCase):
    def test_choice(self):
        p = {"threshold": 0.35}
        a = np.array([0.15, 0.35, 0.30, 0.20])
        self.assertEqual(h.choose(a, p, "memory"), "high")
        self.assertEqual(h.choose(a, p, "swapped"), "binary")
        self.assertEqual(h.choose(h.decode(h.encode(a)), p, "memory"), "high")
        a[1] += 0.0002
        a[3] -= 0.0002
        self.assertEqual(h.choose(a, p, "memory"), "binary")
        self.assertEqual(len(set(h.ARMS)), len(h.ARMS))

    def test_update(self):
        w = np.full(4, 0.25)
        key = (2, 1.2)
        before = h.encode(w)
        for mode, time in [
            ("memory", [0.3, 0.25, 0.2, 0.25]),
            ("legacy", [0.4, 0.25, 0.1, 0.25]),
            ("total", w),
            ("plain", w),
        ]:
            state = h.next_odds(before, (np.ones(4), w, 0.2, key, mode))
            np.testing.assert_allclose(h.decode(state), time)
            np.testing.assert_equal(
                h.next_odds(state, (None, w, 0.2, key, mode)), state
            )
        self.assertFalse(h.contradict((2, 1.0), np.ones(4), w))

    def test_direct(self):
        p = np.eye(35)[[22, 8, 9, 6]]
        p[1] = 1 / 35
        x = np.arange(105).reshape(3, 35) / 40 + 0.1
        w = np.array([0.3, 0.4, 0.2, 0.1])
        for branch in ("low", "inside", "high", "binary"):
            a, z = h.source(p, w, x, branch)
            b, y = h.source(p, w, x, branch, True)
            np.testing.assert_allclose(a, b)
            np.testing.assert_allclose(z, y)
            np.testing.assert_allclose(z, h.proof(p, x, branch))
