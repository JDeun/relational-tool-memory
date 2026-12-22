import unittest

import numpy as np
import rtm_repair_memoreviseorder_policy as p


class Tests(unittest.TestCase):
    def test_limits(self):
        q = p.reverse(12, np.array([[0.0, 1], [1, 0], [0.4, 0.4]]))
        np.testing.assert_allclose(q, [1, 0, 0.5])
        x = p.policy()["reverse"]
        self.assertGreater(x[3, 0], x[1, 0])
        self.assertGreater(x[1, 7], x[1, 0])

    def test_fail(self):
        with self.assertRaises(ValueError):
            p.reverse(1, np.ones((4, 1)))
