import unittest

import numpy as np
from rtm_repair_memopairwrite_verify import gates


class Gate(unittest.TestCase):
    def test_restore_and_external(self):
        c = np.zeros((2, 2, 22), int)
        c[:, 1, 0] = 20
        c[1, 1, 3] = 19
        a, b = gates(c, np.ones((2, 4, 2)), np.array([False, True]), np.ones(2, bool))
        np.testing.assert_array_equal(a, [False, True])
        np.testing.assert_array_equal(b, False)
