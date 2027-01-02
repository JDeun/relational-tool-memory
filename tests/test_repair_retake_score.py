import unittest

import numpy as np
import rtm_repair_retake_score as s


class Score(unittest.TestCase):
    def test_same_route(self):
        g = np.full((24, 2, 84), 0.5)
        g[..., 0] = 0.53
        b = np.full((24, 2, 310), 0.5)
        r = np.eye(3)
        t = s.evaluate(g, b, r)
        self.assertTrue(t["both"])
        np.testing.assert_array_equal(t["passes"], 2 + 6 * r)
        g[:, 0, 83] = 0.53
        g[0, 0, 83] = 0
        self.assertFalse(s.evaluate(g, b, r)["both"])
        with self.assertRaises(ValueError):
            s.evaluate(g, b, r + 1)
