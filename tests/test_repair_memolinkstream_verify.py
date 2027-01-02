import unittest

import numpy as np
from rtm_repair_memolinkstream_verify import gains


class Comparisons(unittest.TestCase):
    def test_independent_fixed(self):
        values = np.array([[8, 6, 1, 7, 3], [-8, -6, -3, -7, -1]])
        np.testing.assert_array_equal(gains(values), [[2, 1], [-2, -7]])
