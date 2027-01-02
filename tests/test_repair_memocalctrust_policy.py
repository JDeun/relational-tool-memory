import unittest

import numpy as np
import rtm_repair_memocalctrust_policy as p


class Evidence(unittest.TestCase):
    def test_empty(self):
        np.testing.assert_array_equal(p.route(False, 0.25, 0.6), [0, 2, 0, 1, 0, 1, 1])
        np.testing.assert_array_equal(p.route(False, 0.25, 0.75), [1, 2, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(p.route(True, 0.25, 0.6), [2, 2, 0, 1, 0, 2, 2])

    def test_match(self):
        s = np.zeros((64, 2, 4, 2, 3, 2), int)
        s[1, 1, 3] = 1
        s[1, 0, 2] = 1
        x = p.policy({"support": s})
        np.testing.assert_array_equal(x["common"][1], [[1, 1], [0, 0]])
        self.assertEqual(x["route"].shape, (64, 2, 2, 3, 3, 7))
