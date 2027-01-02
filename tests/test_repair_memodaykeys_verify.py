"""A symmetric source preference cannot suppress both memories."""

import unittest

import numpy as np
from rtm_repair_memodaykeys_verify import signed_mass


class SignedTests(unittest.TestCase):
    def test_symmetric_floor(self):
        x = np.linspace(-80, 80, 401)
        z = np.stack((np.full_like(x, 2.0), np.exp(x), np.exp(-x)), 1)
        mass = (z / z.sum(1, keepdims=True)).reshape(1, 1, 401, 1, 3)
        check = signed_mass(mass)
        self.assertEqual(check["minMemory"].item(), 0.5)
        self.assertLess(check["signedError"].item(), 1e-12)
        np.testing.assert_allclose(mass[0, 0, :, 0, 1], (1 + np.exp(-x)) ** -2)
        mass[0, 0, 0, 0] = [0.6, 0.2, 0.2]
        with self.assertRaises(ValueError):
            signed_mass(mass)
        mass[0, 0, 0, 0] = [0.2, 0.4, 0.4]
        with self.assertRaises(ValueError):
            signed_mass(mass)
