import unittest

import numpy as np
import rtm_repair_memodaydory_plumquail as r


class Product(unittest.TestCase):
    def test_cross(self):
        v = np.ones((1, 2, 1))
        y = np.array([1, -1]).reshape(1, 2, 1, 1)
        l = (y + 1) // 2
        self.assertEqual(r.cross(v, l * y).item(), 1)
        self.assertEqual(r.cross(v, y).item(), 0)
