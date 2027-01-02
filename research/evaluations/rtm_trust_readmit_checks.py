"""Hysteresis and reset after a failed return."""

import unittest

import numpy as np
import rtm_trust_readmit as run


class Readmit(unittest.TestCase):
    def test_recheck(self):
        q = np.array([0.2, 0.8, 0.7, 0.8, 0.8, 0.9, 0.2, 0.8, 0.9])
        d = np.array([-2.0, 4.0, -0.2, 0.2, 0.0, 0.5, -5.0, 5.0, 1.0])
        cases = {
            "immediate": [[0, 1], [6, 7]],
            "next": [[0, 4], [6, 8]],
            "positive": [[0, 5], [6, 8]],
            "double": [[0, 8]],
            "never": [[0, None]],
        }
        for k, expected in cases.items():
            w, e = run.schedule(q, d, k)
            self.assertEqual(e, expected)
            for t in range(1, len(q)):
                np.testing.assert_array_equal(run.schedule(q[:t], d[:t], k)[0], w[:t])

    def test_no_holds(self):
        q = np.full(15, 0.3)
        for k in run.MODES:
            w, e = run.schedule(q, np.zeros_like(q), k)
            self.assertEqual(e, [])
            np.testing.assert_array_equal(w, q)
