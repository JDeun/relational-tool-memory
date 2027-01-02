import unittest

import numpy as np
import rtm_repair_livepair_score as score


class FreshError(unittest.TestCase):
    def test_unidentifiable(self):
        mass = score.distributions()
        hist = mass.reshape(13, 2, 81, 9).sum(-1)
        np.testing.assert_allclose(hist[-1, 0], hist[-1, 1])
        np.testing.assert_allclose(hist[7, 0], hist[8, 1])
        self.assertFalse(np.array_equal(mass[-1, 0], mass[-1, 1]))

    def test_live_signatures(self):
        mass = score.distributions()
        fresh = mass.reshape(13, 2, 81, 9).sum(-2)
        obs = score.src.OBS[:9, 4:]
        np.testing.assert_allclose(fresh[0, 0] @ obs, 0.9 * 4 / 7)
        np.testing.assert_allclose(fresh[10, 0] @ obs, -4 / 7)
        np.testing.assert_allclose(fresh[11] @ obs, 0.0)
        self.assertAlmostEqual(fresh[11, 0, 4], 1.0)

    def test_budget(self):
        for x in ([5, 4, 1, -1], [3, 3, -1, -1], [6, -1, -1, -1]):
            with self.assertRaises(ValueError):
                score.evaluate({"sequence": np.array([[x]])}, None, None)
