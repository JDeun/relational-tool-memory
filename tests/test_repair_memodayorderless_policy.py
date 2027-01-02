import unittest

import numpy as np
from rtm_repair_memodayorderless_policy import correct


class OrderlessPolicyTest(unittest.TestCase):
    def test_only_conflicts_with_no_evidence(self):
        x = np.array(
            [
                [1, -1, 1, 0, 0],
                [-1, 1, 0, 0, 0],
                [-1, -1, 1, 0, 0],
                [1, -1, 0, 1 / 3, 1 / 3],
                [1, -1, 1, 2 / 3, 0],
            ]
        )
        p = np.array([0.3, 0.6, 0.7, 0.9, 0.1])
        fixed, mask = correct(p, x)
        np.testing.assert_array_equal(mask, [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(fixed, [0.5, 0.5, 0.7, 0.9, 0.1])
        np.testing.assert_array_equal(correct(p, x[:, [1, 0, 2, 3, 4]])[0], fixed)
