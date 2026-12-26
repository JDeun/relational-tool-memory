import unittest

import numpy as np
from rtm_repair_causecal_verify import witness


class Witness(unittest.TestCase):
    def test_joint_visible_signs(self):
        pair = witness()
        np.testing.assert_allclose(
            pair[:, 0] / pair[:, 1], np.array([127, 37, 43, 43]) / 250
        )
        self.assertEqual(sum(pair[:, 0] / pair[:, 1]), 1.0)
