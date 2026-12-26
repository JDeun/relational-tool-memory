import unittest

import numpy as np
from rtm_repair_memoquotaaudit_score import contrast


class StreamContrasts(unittest.TestCase):
    def test_baselines(self):
        s = np.ones((6, 6, 3)) * 0.7
        s[:, 5] = [0.72, 0.75, 0.70]
        s[:, 4, 2] = 0.74
        s[:, 2, 0] = 0.75
        a = contrast(s)
        np.testing.assert_allclose(
            a["delta"],
            [[0.02, 0.02, -0.03, 0.02, -0.02], [0.05, 0.05, 0.05, 0.05, 0.01]],
        )
        np.testing.assert_array_equal(a["pass"], [False, True])
        np.testing.assert_array_equal(a["internal"], False)
        np.testing.assert_allclose(a["interval"][..., 1], a["delta"])

    def test_bootstrap_pairs(self):
        s = np.zeros((8, 6, 3))
        s[1::2, :, :] = 1
        z = contrast(s)
        np.testing.assert_array_equal(z["interval"], 0)
