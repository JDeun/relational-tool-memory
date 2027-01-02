import unittest

import numpy as np
import rtm_repair_memocalcselect_policy as p


class Routes(unittest.TestCase):
    def test_rules(self):
        a = np.array([[2, 2], [0, 0], [4, 2], [3, 0], [1, 2]])
        b = np.array([[2, 0], [0, 0], [2, 1], [2, 0], [0, 0]])
        c = p.decide(a, b, 1)
        np.testing.assert_array_equal(c[:, 0], [2, 1, 1, 1, 1])
        np.testing.assert_array_equal(c[:, 6], [2, 1, 2, 2, 1])
        np.testing.assert_array_equal(c[:, 7], [2, 1, 2, 2, 1])
        np.testing.assert_array_equal(p.decide(a[:, ::-1], b[:, ::-1], 1), c)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            p.decide(np.array([[4, 7]]), np.array([[0, 9]]), 0)
