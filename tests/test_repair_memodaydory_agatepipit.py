import unittest

import numpy as np
import rtm_repair_memodaydory_agatepipit as a


class Replacement(unittest.TestCase):
    def test_empty(self):
        self.assertTrue(np.array_equal(a.suffix([]), np.eye(81)))

    def test_forward(self):
        x = np.random.default_rng(88799001).uniform(0.2, 0.7, (4, 81))
        z = a.h.unit(x[0]) @ a.suffix(x[1:])
        np.testing.assert_allclose(a.h.unit(z), a.h.change(x))
