import unittest

import numpy as np
import rtm_repair_memodaydory_sandypointchat as z


class TestRedraw(unittest.TestCase):
    def test_zero(self):
        rng = np.random.default_rng(154056001)
        tags = rng.random((9, 27)) < 0.5
        l = rng.random((8, 27, 9))
        r = z.d.OLD.ravel()
        for a, b in zip(z.factors(l, tags, r, 0.2, 0), z.y.factors(l, tags, r, 0.2)):
            np.testing.assert_allclose(a, b)

    def test_fresh(self):
        rng = np.random.default_rng(154056002)
        tags = rng.random((9, 52)) < 0.5
        l = rng.random((8, 52, 9))
        r = z.d.OLD.ravel()
        q = z.Choice(0.15, 1.0, np.array([0.2, 0.6, 0.2]))
        v, _ = z.read(l, tags, r, q)
        np.testing.assert_allclose(v, np.tile(r, (52, 1)))

    def test_tying(self):
        rng = np.random.default_rng(154056003)
        l = rng.random((8, 13, 9))
        tags = rng.random((9, 13)) < 0.5
        r = z.d.OLD.ravel()
        for a, b in zip(
            z.factors(l, tags, r, 0.4, 0.18), z.factors(l, tags, r, 0.4, 0.18, True)
        ):
            np.testing.assert_allclose(a, b)

    def test_trials(self):
        m, selected, _, trace = z.fit(154056004, n=96)
        self.assertEqual(len(trace), 36)
        self.assertEqual(selected["temporary"].hazard, 0.0)
        self.assertEqual(selected["lasting"].eps, 0.0)
        for k in z.m.CASES:
            self.assertAlmostEqual(
                sum(z.trial(154056010 + k, k, m, selected, 48)["posterior"]), 1.0
            )
