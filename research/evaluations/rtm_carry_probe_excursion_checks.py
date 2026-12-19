"""R1859. Validate conditional information independently of stable mass."""

import unittest

import numpy as np
import rtm_carry_probe_excursion as study


class Select(unittest.TestCase):
    def test_conditional(self):
        a = np.zeros((3, 2, 3, 2))
        a[0, :, :, 0] = 1.0
        a[1, 0, 1, 1] = 1
        a[1, 1, 2, 0] = 1
        a[2, 0, 0, 0] = 1.0
        info, p = study.select(a)
        np.testing.assert_allclose(info, [0, 1, 0], atol=1e-12)
        np.testing.assert_array_equal(p, [0, 1, 0])
        a[:, :, 0, :] = 5000
        np.testing.assert_array_equal(info, study.select(a)[0])
        a[0] = a[1]
        np.testing.assert_array_equal(study.select(a)[1], [0.5, 0.5, 0.0])
        np.testing.assert_array_equal(study.select(a * 0)[1], np.full(3, 1 / 3))
