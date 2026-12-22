import unittest

import numpy as np
from rtm_repair_memolinkprobe_verify import compare


class Best(unittest.TestCase):
    def test_only_fixed(self):
        x = np.array([[8, 3, 1, 3, 7, 1, 1, 0, 10, 11], [4, 2, 4, 3, 2, 0, 1, 1, 6, 5]])
        np.testing.assert_array_equal(compare(x) * 8192, [[1, 5], [0, 2]])
