import unittest

import numpy as np
import rtm_repair_memolinkuse_policy as p


class Select(unittest.TestCase):
    def test_index(self):
        c = {
            "current": np.array([[2, 1], [1, 0]]),
            "future": np.arange(12).reshape(2, 2, 3) % 4,
        }
        np.testing.assert_array_equal(
            p.assemble(c, np.array([3, 1])), [[[2, 2], [1, 1]], [[1, 2], [0, 1]]]
        )
        with self.assertRaises(ValueError):
            p.assemble(c, np.array([3, 0]))
