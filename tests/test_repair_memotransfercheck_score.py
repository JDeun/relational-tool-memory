import unittest

import numpy as np
import rtm_repair_memotransfercheck_score as s


class Screen(unittest.TestCase):
    def test_separate_gates(self):
        g = np.full((2, 16, 5, 17, 7), 0.5)
        raw = [{"control": np.zeros((3, 2, 120, 4))} for _ in range(2)]
        g[..., 0, 0] = 0.55
        g[1, ..., 8, 5] = 0.54
        y = s.summarize(g, raw)
        np.testing.assert_array_equal(y["signal"], True)
        np.testing.assert_array_equal(y["superior"], [True, False])
        raw[0]["control"][0, 0, 0, 0] = 0.01
        g[1, ..., 0, 1] = 0.55
        y = s.summarize(g, raw)
        np.testing.assert_array_equal(y["preserved"], [False, True])
        np.testing.assert_array_equal(y["keep"], [True, False])
        np.testing.assert_array_equal(y["superior"], False)

    def test_small_mean(self):
        g = np.full((2, 16, 5, 17, 7), 0.5)
        g[..., 0, 0] = 0.504
        y = s.summarize(g, [{"control": np.zeros((3, 2, 120, 4))}] * 2)
        self.assertTrue((y["againstRandom"] < 0.05).all())
        self.assertFalse(y["signal"].any())
