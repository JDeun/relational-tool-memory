import unittest

import numpy as np
from rtm_repair_memowitnessoverlap_score import aggregate


class AggregateTests(unittest.TestCase):
    def test_tool_weights_and_control(self):
        x = np.full((2, 64, 8, 6), 0.6)
        x[:, 5, 0, 0] = 0.7
        x[:, 5, 0, 2] = 0.71
        x[0, :, 4, 0] = 0.68
        x[1, :, 6, 0] = 0.69
        x[:, :, 7, 0] = 1
        keep = np.ones((3, 64), bool)
        keep[1:] = False
        keep[1, :6] = True
        keep[2, 5] = True
        z = aggregate(x, keep)
        np.testing.assert_allclose(
            z["summary"][0, :, 0, 0], [0.6 + 0.1 / 64, 0.6 + 0.1 / 6, 0.7]
        )
        np.testing.assert_array_equal(
            z["meets"][:, 2], [[False, True, True], [False, True, False]]
        )
        np.testing.assert_allclose(
            z["diff"][:, 2], [[-0.01, 0.1, 0.02], [-0.01, 0.1, 0.01]]
        )
