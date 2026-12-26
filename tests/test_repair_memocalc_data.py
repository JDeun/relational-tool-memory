import unittest

import numpy as np
import rtm_repair_memocalc_data as d


class Panel(unittest.TestCase):
    def test_values(self):
        a = d.capture(d.cases())["runs"]
        self.assertEqual(a.shape, (64, 3, 3))
        self.assertEqual((a[:, 0, 1] == a[:, 0, 2]).sum(), 16)
        self.assertTrue((a[:, 1, 1] != a[:, 1, 2]).all())

    def test_detect(self):
        x = list(d.cases())
        x[1] = (*x[1][:-1], (0,) * 6)
        with self.assertRaises(ValueError):
            d.capture(x)

    def test_transfer(self):
        z = d.report()[1]
        self.assertEqual(z["trainKey"].shape, (480, 19))
        self.assertEqual(len(set(z["purposes"].flat)), 128)
        np.testing.assert_array_equal(z["testKey"][::4, 0, 0], z["testKey"][::4, 1, 0])
        np.testing.assert_array_equal(
            z["testText"][::4, 0, 0], z["testText"][::4, 1, 0]
        )
        np.testing.assert_array_equal(z["testKey"][::4, :, 2], z["testKey"][::4, :, 3])
        self.assertEqual(z["testKey"].shape, (64, 2, 4, 2, 19))
