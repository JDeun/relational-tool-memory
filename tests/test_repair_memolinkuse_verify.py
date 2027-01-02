import unittest

import numpy as np
from rtm_repair_memolinkuse_verify import groups


class Group(unittest.TestCase):
    def test_old_and_new(self):
        g = groups(np.arange(8), np.array([False, True] * 4))
        np.testing.assert_array_equal(g.sum(1), [3, 5, 2, 3])
        np.testing.assert_array_equal(g[1], g[2] | g[3])
