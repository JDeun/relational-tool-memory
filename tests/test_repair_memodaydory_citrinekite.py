import unittest

import numpy as np
import rtm_repair_memodaydory_citrinekite as c


class Conditional(unittest.TestCase):
    def test_mixed(self):
        x = np.ones((3, 4, 3))
        v = x.copy()
        v[0] *= 0
        v[1] *= -1
        v[2] *= 2
        data, short, size = c.compress(c.e.Memory(x, v, None, None, None))
        self.assertEqual((short, size), (2, 14))
        np.testing.assert_array_equal(data[1, :, :, 2], np.zeros((4, 3)))

    def test_all(self):
        self.assertEqual(c.code.LIMIT, 2176782336)
