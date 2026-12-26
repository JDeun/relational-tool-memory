import unittest

import numpy as np
import rtm_carry_online_budget_stream_information_score as study


class TestInformationScore(unittest.TestCase):
    def test_both_sides(self):
        gain = np.array([[[1.0], [3.0]], [[5.0], [7.0]]])
        h = np.array([[[0, 1], [1, 0]]])
        w = np.array([[[1.0, 0.0], [0.5, 0.5]]])
        on = np.array([[[True, True], [False, False]]])
        res = study.direct_blocks(gain, h, h * 0, on, w)
        np.testing.assert_allclose(res[:, 0], [7 / 4, 2.0])

    def test_eight_assignments(self):
        z = np.arange(8 * 16 * 2 * 2 * 18).reshape(8, 16, 2, 2, 18)
        v = study.primary(z)
        np.testing.assert_array_equal(v[..., :18], z[0])
        for k in range(1, 8):
            np.testing.assert_array_equal(v[..., 17 + k], z[k, ..., 0])
