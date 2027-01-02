import unittest

import numpy as np
from rtm_repair_memofixedmix_precision import intervals


class MarginRobustness(unittest.TestCase):
    def test_nested(self):
        a = np.array(
            [[1.0, -1.0], [0.01, 0.01], [0.0, 0.0], [0.002, 0.4], [-0.001, 0.02]]
        )
        np.testing.assert_array_equal(
            intervals(a, 0)[:, 1:], [[1, 1], [0, 0], [0, 0], [0, 0], [1, 1]]
        )
        np.testing.assert_array_equal(
            intervals(a, 0.003)[:, 1:], [[1, 1], [0, 0], [0, 1], [0, 1], [0, 1]]
        )
        with self.assertRaises(ValueError):
            intervals(a, -0.003)
