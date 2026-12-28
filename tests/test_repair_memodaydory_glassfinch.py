import unittest

import numpy as np
import rtm_repair_memodaydory_glassfinch as a


class Trust(unittest.TestCase):
    def test_boundary(self):
        for d, v in [
            ([1.0, 1.0], 0.0),
            ([0.3, 0.6], 0.0),
            ([2.0, 4.0], 1.0),
            ([3.0, 1 / 3], 0.5),
        ]:
            self.assertAlmostEqual(a.optimal(np.array(d)), v)
        self.assertLess(max(map(max, a.SINGLE)), min(map(min, a.DOUBLE)))
        self.assertEqual(len(set(a.DOUBLE)), 12)

    def test_causal(self):
        x = np.array([3.0, 1.0, 1 / 3])
        a1, h = a.sequence(x)
        self.assertAlmostEqual(a1[1], 0.725)
        x[-1] = 123
        a2, h2 = a.sequence(x)
        np.testing.assert_array_equal(a1, a2)
        self.assertNotEqual(h, h2)
