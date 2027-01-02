import unittest

import numpy as np
from rtm_repair_memofollowprobe_supplement import recheck


class Balanced(unittest.TestCase):
    def test_one_stream_one_family_known_pattern(self):
        truth = np.zeros((8192, 2, 2), bool)
        actions = np.ones((2, 8192, 2, 2, 2, 23), bool)
        actions[0, ..., 1, 0] = False
        actions[1, ..., 1, 22] = False
        x = recheck(actions, truth, np.arange(8192) % 16)
        np.testing.assert_equal(x[0], np.ones((5, 2)))
        np.testing.assert_equal(x[1, -1], [-1.0, -1.0])
        np.testing.assert_equal(x[1, :4], np.zeros((4, 2)))
