import unittest

import numpy as np
import rtm_repair_auditbound_verify as v


class Cert(unittest.TestCase):
    def test_minimum(self):
        x, f = v.minimum([1, 0, 0, 1])
        self.assertAlmostEqual(x, 0.25)
        self.assertAlmostEqual(f(0.5), 0.25)

    def test_invalid(self):
        law = np.full((2, 4, 20), 0.05)
        args = (law, np.full((2, 20), 0.5), np.zeros(40))
        np.testing.assert_allclose(v.certify(*args, np.zeros(48)), 0.8)
        with self.assertRaises(ValueError):
            v.certify(*args, np.ones(48))
