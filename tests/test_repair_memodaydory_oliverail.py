import unittest

import numpy as np
import rtm_repair_memodaydory_oliverail as j


class Orbit(unittest.TestCase):
    def test_average(self):
        a = j.orbit()
        np.testing.assert_allclose(a.sum(1), 1)
        np.testing.assert_allclose(a @ a, a)

    def test_flat(self):
        np.testing.assert_allclose(j.estimate(np.ones((2304, 81))), j.a.PRIOR)
