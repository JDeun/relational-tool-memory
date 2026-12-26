import unittest

import numpy as np
from rtm_repair_widefusion_verify import validate


class Verify(unittest.TestCase):
    def test_corruption(self):
        z = np.zeros((4, 128))
        f = {
            "episode": np.zeros((2, 4, 128)),
            "u": z,
            "drop": z,
            "bank": np.zeros((2, 4, 44, 128)),
        }
        votes = np.zeros((4, 19, 128))
        validate(f, 0, (z, z, z, votes))
        votes[1, 18, 94] = 1
        with self.assertRaises(ValueError):
            validate(f, 0, (z, z, z, votes))
