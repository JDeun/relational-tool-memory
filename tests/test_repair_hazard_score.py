import unittest

import numpy as np
import rtm_repair_hazard_score as h


class ScoreTests(unittest.TestCase):
    def test_changing_boundaries(self):
        start = np.arange(8).reshape(2, 2, 2) * 10 + 110
        stop = 719 - start
        ticks = np.arange(720)
        value = np.broadcast_to(ticks, (2, 3, 2, 2, 720))
        out = h.averages(value, start, stop)
        for i, g, p in np.ndindex(start.shape):
            s, e = start[i, g, p], stop[i, g, p]
            want = [(s - 1) / 2, (s + e - 1) / 2, (e + 719) / 2, 719 / 2, (s + 719) / 2]
            np.testing.assert_allclose(out[i, :, g, p], np.broadcast_to(want, (3, 5)))

    def test_payoff_broadcast(self):
        start = np.full((2, 2, 2), 191)
        stop = start + 301
        signs = np.ones((2, 2, 2, 3, 2, 2, 2, 720), np.int8)
        signs[:, :, 1, ..., 191:492] = -1
        edge = np.ones((2, 3, 2, 2, 720))
        edge[1, 1, 0, 1] = -1
        rate = h.grade(signs, edge, start, stop)
        np.testing.assert_allclose(rate[1, 1, 1, 1, 0, 0, 1, :3], [0.4, 0.8275, 0.4])
        np.testing.assert_allclose(rate[1, 0, 0, 1, 0, 0, 1], 0.4)
        np.testing.assert_allclose(rate[1, 1, 1, 1, 0, 1, 1, :3], [0.8275, 0.4, 0.8275])
        with self.assertRaises(ValueError):
            h.grade(signs, edge, start, start)
        with self.assertRaises(ValueError):
            h.grade(signs, edge * 2, start, stop)
        with self.assertRaises(ValueError):
            h.grade(signs * 2, edge, start, stop)
