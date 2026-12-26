import unittest

import numpy as np
from rtm_repair_memoquotashift_score import evaluate


class Sensitivity(unittest.TestCase):
    def test_linear_and_threshold(self):
        r = np.arange(9) / 8
        w = np.stack([r, 1 - r], axis=1)
        actions = np.zeros((2, 2, 6, 2))
        actions[:, 1, 0, 1] = 1
        actions[0, 0, 1, 0] = 1
        actions[1, :, 1, 0] = 1
        z = evaluate(
            {"rate": r, "weight": w, "target": np.zeros((2, 2)), "actions": actions}
        )
        np.testing.assert_array_equal(z["coeff"][0, 0], [0, 1])
        np.testing.assert_array_equal(z["delta"][:, 0], 2 * r - 1)
        np.testing.assert_array_equal(z["pass"], [False, True])
