import unittest

import numpy as np
import rtm_repair_memodaydory_silverwaxbill as e


class Scale(unittest.TestCase):
    def test_positive(self):
        a = e.soft(np.array([1000.0, 1001.0, 999.0]))
        self.assertAlmostEqual(a.sum(), 1.0)
        self.assertEqual(a.argmax(), 1)

    def test_split(self):
        labels = e.modes(np.random.default_rng(129181001), 25, 2)
        self.assertEqual((labels == 25).sum(), 8)
