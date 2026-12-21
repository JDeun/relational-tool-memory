import unittest

import numpy as np
import rtm_repair_ruletransfer_policy as p


class Choices(unittest.TestCase):
    def test_methods(self):
        source = np.zeros((2, 12, 8, 251))
        source[..., 3] = 1
        source[..., 6] = 0.9
        source[:, :, 0, 6] = 0.2
        source[..., 8] = 0.75
        source[..., 9] = 0.75
        y = p.select(source)
        np.testing.assert_array_equal(y["choice"], [[6, 8], [6, 8]])
        self.assertFalse(y["short"][:, :, 2].any())

    def test_boundary(self):
        g = np.full((2, 12, 8, 251), 0.7)
        g[:, :, :, 6] = 0.695
        g[:, :, :, 7] = 0.69
        np.testing.assert_array_equal(
            p.select(g)["short"][0, :, :2],
            [[False, False], [True, False], [True, True]],
        )
        with self.assertRaises(ValueError):
            p.select(g[0])
