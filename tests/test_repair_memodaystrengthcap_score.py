import unittest

import numpy as np
from rtm_repair_memodaystrengthcap_score import count


class Strengths(unittest.TestCase):
    def test_only_count_each_event_once(self):
        first = np.zeros((2, 8, 9, 16, 16))
        second = np.zeros((2, 8, 3, 16, 16))
        first[0, 0, 8, 0, 0] = 1
        second[0, 0, 2, 0, 0] = 1
        second[1, 4, 2, 0, 0] = 1
        tick = np.full((1, 2, 2, 32), 8)
        tick[:, 1] = 0
        plus, minus = count(
            first, second, tick, np.ones((1, 2, 32)), np.ones((16, 16, 2))
        )
        np.testing.assert_array_equal(plus, [[4, 0], [0, 0]])
        np.testing.assert_array_equal(minus, [[0, 0], [4, 0]])
