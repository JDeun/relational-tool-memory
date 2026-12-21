"""Synthetic calibration checks using closed-form mismatch probabilities."""

import unittest
from fractions import Fraction as F
from math import comb

import numpy as np
from rtm_repair_causecal_check import _infer, joint, reference


class CauseCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = reference()

    def test_identical_observations_under_different_causes(self):
        first = joint((F(7, 10), F(1, 10), F(1, 10), F(1, 10)), F(1, 4))
        second = joint((F(157, 250), F(7, 250), F(43, 250), F(43, 250)), F(1))
        self.assertTrue(all(isinstance(x, F) for x in first))
        self.assertEqual(first, second)
        self.assertEqual(first, (F(127, 250), F(37, 250), F(43, 250), F(43, 250)))
        self.assertEqual(sum(first), 1)

    def test_orientation_and_error_limits(self):
        self.assertEqual(
            joint((1, 0, 0, 0), F(0)), (F(16, 25), F(1, 25), F(4, 25), F(4, 25))
        )
        self.assertEqual(joint((1, 0, 0, 0), F(1)), (F(4, 5), F(1, 5), 0, 0))
        self.assertEqual(joint((0, 0, 1, 0), F(1)), (0, 0, F(4, 5), F(1, 5)))
        self.assertEqual(joint((0, 0, 0, 1), F(1)), (0, 0, F(1, 5), F(4, 5)))
        for bad, c in (((1, 0, 0, 0), F(5, 4)), ((1, -1, 1, 0), 0), ((1, 1, 0, 0), 0)):
            with self.assertRaises(ValueError):
                joint(bad, c)

    def test_closed_form_masses(self):
        mass = self.result["mass"]
        self.assertEqual(mass.shape, (2, 5, 5, 17))
        self.assertEqual(mass.dtype, np.float64)
        for monitor, i, j in np.ndindex(2, 5, 5):
            historical = 0 if monitor else (0.2, 0, 0.2, 0.2, 1)[i]
            different_errors = (1 - j / 4) * 2 * 0.8 * 0.2
            p = historical + different_errors - 2 * historical * different_errors
            expected = [comb(16, k) * p**k * (1 - p) ** (16 - k) for k in range(17)]
            np.testing.assert_allclose(mass[monitor, i, j], expected, atol=1e-15)
        np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-15)
        np.testing.assert_array_equal(mass[0, 0], mass[0, 3])
        np.testing.assert_array_equal(mass[1, 0], mass[0, 1])
        np.testing.assert_array_equal(mass[1, :, 4, 0], 1)

    def test_frozen_posterior_mse_and_map(self):
        r = self.result
        grid = np.arange(5) / 4
        likelihood = r["mass"][:, 0].transpose(0, 2, 1)
        posterior = likelihood / likelihood.sum(-1, keepdims=True)
        self.assertEqual(r["posterior"].shape, (2, 17, 5))
        self.assertEqual(r["byTrue"].shape, (2, 5, 5, 5))
        np.testing.assert_allclose(r["posterior"], posterior, atol=1e-15)
        estimate = (posterior * grid).sum(-1)
        np.testing.assert_allclose(r["estimate"], estimate, atol=1e-15)
        loss = (estimate[:, None, None] - grid[:, None]) ** 2
        np.testing.assert_allclose(r["mse"], (r["mass"] * loss).sum(-1), atol=1e-15)
        np.testing.assert_array_equal(r["fixedMse"], (grid - 0.5) ** 2)
        classified = np.eye(5)[posterior.argmax(-1)]
        expected = np.einsum("matk,mkp->matp", r["mass"], classified)
        np.testing.assert_allclose(r["byTrue"], expected, atol=1e-15)
        np.testing.assert_array_equal(r["byTrue"][1, :, 4, 4], 1)
        np.testing.assert_array_equal(r["byTrue"][0, 4, 4, 0], 1)

    def test_exact_tie_and_near_tie(self):
        row = [F(0), F(1), F(1), F(1, 2), F(0)]
        _, _, best = _infer(row)
        self.assertEqual(best, 1)
        row[2] += F(1, 10**40)
        _, _, best = _infer(row)
        self.assertEqual(best, 2)
