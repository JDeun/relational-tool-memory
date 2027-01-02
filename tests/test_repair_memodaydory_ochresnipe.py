import unittest

import numpy as np
import rtm_repair_memodaydory_ochresnipe as d


class Remainder(unittest.TestCase):
    def test_boundary(self):
        self.assertFalse(d.safe(1.0, 0.5))
        self.assertTrue(d.safe(0.02, 0.99))

    def test_cancellation(self):
        a = np.array([[0.0, 0.5, -0.5]] * 2)
        b = a * np.array([[1], [-1]])
        np.testing.assert_equal(abs(a).sum(1), abs(b).sum(1))
        self.assertEqual(abs(a.mean(0)).sum() - abs(b.mean(0)).sum(), 1.0)
