import unittest

import numpy as np
import rtm_repair_fitcase_score as s
import test_repair_fitcase_counts as fixture


class Compare(unittest.TestCase):
    def test_tally(self):
        t = fixture.FitcaseCounts()
        t.setUp()
        t.votes[0, 0, :, 0] = t.truth
        t.votes[1, 0, :, 1:] = -t.truth[:, None]
        f = {
            **t.f,
            "calls": np.ones(s.p.prior.prev.PATH, dtype=int),
            "use": np.zeros(s.p.prior.prev.PATH, dtype=int),
            "passed": np.ones(2, bool),
        }
        result = s.integrate(t.index, f, t.mass)
        for key, x in t.score().items():
            np.testing.assert_allclose(result[key], x, atol=1e-11)

    def test_calibration_and_threshold(self):
        g = np.full((8, 2, 498), 0.6)
        g[..., 0] = 0.63
        b = np.full((8, 2, 2), 0.25)
        b[..., 1] = 0.20

        def result():
            return s.summarize(g, b, np.ones(2, bool))

        self.assertTrue(result()["both"])
        self.assertTrue(result()["calibrated"].all())
        g[..., 3] = 0.601
        self.assertFalse(result()["both"])
        b[0, :, 1] = 0.8
        self.assertFalse(result()["calibrated"].any())
