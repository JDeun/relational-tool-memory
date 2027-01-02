import unittest

import numpy as np
import rtm_repair_memoclip_policy as p
from test_repair_memoclip_verify import fixture


class ClipTest(unittest.TestCase):
    def test_votes(self):
        x = p.policy([fixture(), fixture(0.25)])["paths"]
        np.testing.assert_array_equal(x[0, 0, 0, 1, 1, 1], [-1, -1, -1, -1])
        np.testing.assert_array_equal(x[1, 0, 0, 1, 1, 1], [-1, -1, -1, 1])

    def test_leak(self):
        r = fixture()
        r["clip"][5] *= -1
        with self.assertRaises(AssertionError):
            p.policy([fixture(), r])
