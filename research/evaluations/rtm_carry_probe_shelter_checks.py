"""R1875. Check marginal and conditional constraints including empty rows."""

import unittest

import numpy as np
import rtm_carry_probe_shelter as study


class ShelterTests(unittest.TestCase):
    def test_empty(self):
        a = np.eye(6).reshape(6, 3, 2)
        b = np.roll(a, 2, axis=0)
        for k in range(3):
            for mode in ("joint", "mass", "conditional"):
                z = study.protect(a, b, k, mode)
                # If neither distribution assigns mass to k, the other
                # rows retain the corrected distribution even in joint mode.
                touched = (a[:, k] + b[:, k]).sum(-1) > 0
                expected = b.copy()
                if mode != "conditional":
                    expected[touched] = a[touched]
                np.testing.assert_array_equal(z, expected)

    def test_marginal_and_conditionals(self):
        rng = np.random.default_rng(187501)
        a, b = rng.dirichlet(np.ones(6), size=(2, 15)).reshape(2, 15, 3, 2)
        for k in range(3):
            for mode in ("joint", "mass", "conditional"):
                z = study.protect(a, b, k, mode)
                v = z[:, k]
                x = (a if mode != "conditional" else b)[:, k]
                y = (a if mode != "mass" else b)[:, k]
                np.testing.assert_allclose(v.sum(-1), x.sum(-1))
                np.testing.assert_allclose(v[:, 0] / v[:, 1], y[:, 0] / y[:, 1])
                np.testing.assert_allclose(study.protect(b, b, k, mode), b)
