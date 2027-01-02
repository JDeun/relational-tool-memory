import unittest

import numpy as np
from rtm_repair_memoquotapanel_score import compare


class Panel(unittest.TestCase):
    def test_gate(self):
        a = np.zeros((3, 2, 2, 4))
        a[..., 1] = 0.82
        b = np.zeros_like(a)
        b[..., 1] = 0.05
        b[:2, 0, 0, 1] = 0.04
        a[0, 1, 1, 2] = 0.83
        d = np.array([0.5, 0.5, 0.5, 0.5, 0.81, 0.78])
        z = compare(a, b, d)
        np.testing.assert_array_equal(z["stable"], [[False, True], [True, True]])
        np.testing.assert_array_equal(z["internal"], False)
