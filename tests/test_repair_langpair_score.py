import unittest

import numpy as np
import rtm_repair_langpair_score as s


class LanguagePairs(unittest.TestCase):
    def test_mapping(self):
        observations = np.broadcast_to(
            np.arange(4)[:, None, None, None], (4, 2, 21, 64)
        )
        lang = np.arange(64) % 2 ^ (np.arange(4)[:, None] % 2)
        x = s.cross(observations, lang)
        np.testing.assert_array_equal(x[:, :, 0, 0, 0], [[0, 2], [1, 3]])
        np.testing.assert_array_equal(x[:, :, 0, 0, 1], [[1, 3], [0, 2]])
        lang[1, 0] ^= 1
        with self.assertRaises(ValueError):
            s.cross(observations, lang)

    def test_interaction(self):
        x = np.full((2, 2, 2, 21, 64), 0.6)
        pair = np.arange(128).reshape(64, 2) % 8
        ok = np.ones((4, 2), bool)
        x[1, 1, :, 7] = 0.612
        x[1, 1, :, 8] = 0.61
        x[1, 1, 0, 20] = 0.62
        out = s.analyze(x, pair, ok)
        np.testing.assert_allclose(out["lexInteraction"][1], 0.002)
        np.testing.assert_array_equal(
            out["matchUnique"], [[False, False], [False, True]]
        )
        np.testing.assert_array_equal(out["matchImproved"][1], True)
        ok[1, 1] = False
        self.assertFalse(s.analyze(x, pair, ok)["matchUnique"].any())

    def test_exclusion(self):
        x = np.full((2, 2, 2, 21, 64), 0.6)
        x[0, 0, :, 7, ::4] = 0.68
        out = s.analyze(x, np.arange(128).reshape(64, 2) % 8, np.ones((4, 2), bool))
        self.assertGreater(out["matchGain"][0, 0], 0.005)
        self.assertFalse(out["matchImproved"].any())
