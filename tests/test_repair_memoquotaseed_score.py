import unittest

import numpy as np
from rtm_repair_memoquotaseed_score import gates


class Stability(unittest.TestCase):
    def test_paired(self):
        a = np.full((3, 2, 2, 10), 0.75)
        a[:, 1, :, 0] = [[0.8, 0.93], [0.8, 0.75], [0.74, 0.93]]
        passed = np.ones((3, 2, 2), bool)
        passed[2, 1, 1] = False
        z = gates({"pass": passed, "accuracy": a})
        np.testing.assert_array_equal(z["stable"], [True, False])
        np.testing.assert_array_equal(
            z["improve"], [[True, True], [True, False], [False, False]]
        )
