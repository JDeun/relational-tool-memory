"""Independent synthetic checks of the endpoint-role mixture."""

import unittest

import numpy as np
from rtm_patch_weights import weights


class PatchWeights(unittest.TestCase):
    def test_exact_roles_and_single_changes(self):
        w = weights(0, 0)
        self.assertEqual(w.shape, (2, 4, 4, 4))
        self.assertEqual(w.dtype, np.float64)
        np.testing.assert_array_equal(w[0, :, :2], 0)
        np.testing.assert_array_equal(w[1, :, 2:], 0)
        # k=0 and k=6 contribute complementary BA masses of .05 and .65.
        np.testing.assert_allclose(w[1, 0, 0], [0.17, 0.65, 0.05, 0.13])
        np.testing.assert_allclose(w[0, 3, 2], [0.17, 0.65, 0.05, 0.13])
        expected = np.array([0.05, 0.25, 0.45, 0.65])
        np.testing.assert_allclose(w[1, :, 0, 2], expected)
        np.testing.assert_allclose(w[1, :, 1, 2], expected[::-1])
        np.testing.assert_allclose(w[0, :, 2, 2], expected[::-1])
        np.testing.assert_allclose(w[0, :, 3, 2], expected)

    def test_closed_form_report_and_state_covariance(self):
        switch, error = 0.31, 0.17
        w = weights(switch, error)
        # Conditional on actual role, report error and the physical state
        # are independent. Their marginal covariance follows the binary role.
        p = np.array([1 - switch, 1 - switch, switch, switch])
        report = error + (1 - 2 * error) * p
        contrast = np.array([-0.6, -0.2, 0.2, 0.6])[:, None] * [1, -1, 1, -1]
        ba = 0.35 + (p - 0.5) * contrast
        covariance = p * (1 - p) * (1 - 2 * error) * contrast
        np.testing.assert_allclose(w[1].sum(axis=-1), np.broadcast_to(report, (4, 4)))
        np.testing.assert_allclose(w[..., 2].sum(axis=0), ba)
        np.testing.assert_allclose(w[1, :, :, 2], ba * report + covariance)
        np.testing.assert_allclose(w[1, :, :, 1], (0.7 - ba) * report - covariance)
        np.testing.assert_allclose(w[..., 0].sum(axis=0), 0.17)
        np.testing.assert_allclose(w[..., 3].sum(axis=0), 0.13)

    def test_marginalization_and_symmetries(self):
        for switch in (0, 0.3, 0.5, 1):
            for error in (0, 0.25, 0.5, 1):
                w = weights(switch, error)
                self.assertTrue((w >= 0).all())
                np.testing.assert_allclose(w.sum(axis=(0, 3)), 1, rtol=0, atol=1e-15)
                np.testing.assert_allclose(weights(switch, error, True), w[:, ::-1])
                np.testing.assert_allclose(weights(switch, 1 - error), w[::-1])
                np.testing.assert_allclose(
                    weights(1 - switch, error), w[:, :, [2, 3, 0, 1]]
                )
                np.testing.assert_allclose(
                    w.sum(axis=0), weights(switch, 0).sum(axis=0)
                )
                if error == 0.5:
                    np.testing.assert_allclose(w[0], w[1])

    def test_invalid_inputs(self):
        for bad in (True, None, "0.2", [0.5], -0.01, 1.01, np.inf, np.nan, 0.2j):
            with self.assertRaises(ValueError):
                weights(bad, 0.2)
            with self.assertRaises(ValueError):
                weights(0.2, bad)
        for bad in (0, 1, "true", None):
            with self.assertRaises(ValueError):
                weights(0, 1, bad)
