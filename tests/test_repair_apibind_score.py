import unittest

import numpy as np
import rtm_repair_apibind_score as s


class Domains(unittest.TestCase):
    def test_split(self):
        v = np.zeros((2, 32, 6), int)
        v[0, 16:] = 32
        v[1, :16] = 24
        np.testing.assert_array_equal(s.domains(v)[:, :, 0], [[0, 1], [0.75, 0]])

    def test_wrong_shape(self):
        with self.assertRaises(ValueError):
            s.domains(np.zeros((2, 31, 6)))
