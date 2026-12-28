import unittest

import numpy as np
import rtm_repair_memodaydory_darkibis as m


class ClockTest(unittest.TestCase):
    def test_time(self):
        clock = m.Clock(np.arange(144).reshape(24, 6))
        self.assertEqual([clock[0, 1], clock[0, 0], clock[1, 1]], [1, 6, 13])

    def test_fault(self):
        a, b = [m.stream(np.random.default_rng(92599001), j, 0) for j in (0, 3)]
        np.testing.assert_array_equal(a[:, 1:], b[:, 1:])
        self.assertTrue((a[:, 0] != b[:, 0]).any())
