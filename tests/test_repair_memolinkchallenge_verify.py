import unittest

import numpy as np
from rtm_repair_memolinkchallenge_verify import lead


class Baselines(unittest.TestCase):
    def test_controls(self):
        x = np.arange(21)
        np.testing.assert_array_equal(lead(x) * 16384, [-1, -2, -10])
