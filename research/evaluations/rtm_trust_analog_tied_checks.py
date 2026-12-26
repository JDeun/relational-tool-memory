"""R1845. Check mass preservation, zero support, and idempotence."""

import unittest

import numpy as np
import rtm_trust_analog_tied as study


class Tied(unittest.TestCase):
    def test_average(self):
        m = np.zeros((2, 4, 2))
        m[0, :, 0] = [0.25, 0.5, 0.125, 0.125]
        m[1, 0, 1] = 1.0
        w = np.array([[[0.8, 1.5, 0.5, 1.3], [0.6, 0.7, 1.8, 2.0]]])
        tied = study.tie(m, w)
        np.testing.assert_allclose(tied, [[[0.8, 1.3, 1.3, 1.3], [0.6, 1.0, 1.0, 2.0]]])
        np.testing.assert_allclose(study.tie(m, tied), tied)
        self.assertEqual(w[0, 0, 1], 1.5)
