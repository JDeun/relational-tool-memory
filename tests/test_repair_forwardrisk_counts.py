"""R7389. Synthetic dual certificates and general receipt distributions."""

import math
import unittest

import numpy as np
from rtm_repair_forwardrisk_counts import certificate, independent


def _law(p, b, e):
    agree = p * (1 - e) + b * e
    conflict = p * e + b * (1 - e)
    split = 1 - p - b
    return np.array(
        [
            math.comb(15, c)
            * math.comb(15 - c, s)
            * agree ** (15 - c - s)
            * conflict**c
            * split**s
            for c in range(16)
            for s in range(16 - c)
        ]
    )


class ForwardRiskCertificate(unittest.TestCase):
    def setUp(self):
        # The extra environment has identical peer counts but the opposite
        # gain. A constant policy saturates the extra risk constraint.
        self.env = np.array([[0.2, 0.6, 0.2]] * 12 + [[0.6, 0.2, 0.8]])
        self.x = np.full(136, 0.005 / 0.44)
        self.y = np.zeros(13 + 136)
        self.y[12] = 1

    def test_extra_constraint_does_not_change_training_objective(self):
        self.assertLess(certificate(self.env, self.x, self.y), 1e-12)
        # Without the extra row, every coefficient rewards a full correction.
        dual = np.r_[np.zeros(12), 0.44 * _law(*self.env[0])]
        self.assertLess(certificate(self.env[:12], np.ones(136), dual), 1e-12)

    def test_infeasible_and_suboptimal_certificates(self):
        for factor in (0, 2, -1):
            with self.assertRaises(ValueError):
                certificate(self.env, self.x * factor, self.y)
            with self.assertRaises(ValueError):
                certificate(self.env, self.x, self.y * factor)
        with self.assertRaises(ValueError):
            certificate(self.env, self.x, self.y[:13])
        with self.assertRaises(ValueError):
            certificate(self.env, self.x, self.y * np.nan)


class ForwardRiskCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7389)
        self.index = rng.permutation(np.array(list(np.ndindex(8, 2, 8))))
        y = rng.choice([-1, 1], size=128)
        self.truth = np.stack([y, -y])
        self.raw = np.zeros((2, 4, 2, 128, 252), np.int8)
        for w in (0, 1):
            self.raw[:, w, :, :, 3] = self.truth[w]
            self.raw[:, :, w, :, 251] = self.truth[w]
        self.env = np.array([[0.3, 0, 0.25], [0.7, 0.3, 0.05], [0.5, 0.3, 0.35]])
        self.policy = rng.random((136, 4))
        self.policy[:, 0] = 0
        self.policy[:, 1] = 1

    def tally(self):
        return independent(self.index, self.truth, self.raw, self.env, self.policy)

    def test_nonsymmetric_errors_and_fractional_policies(self):
        result = self.tally()
        self.assertEqual(result.shape, (2, 3, 8, 10))
        for i, (p, b, e) in enumerate(self.env):
            fixed = p + (1 - p - b) * (1 - e)
            probability = _law(p, b, e) @ self.policy
            score = fixed + probability * (1 - e - fixed)
            expected = np.r_[0.5, fixed, score, score]
            np.testing.assert_allclose(
                result[:, i], np.tile(expected, (2, 8, 1)), rtol=0, atol=1e-12
            )

    def test_model_and_operation_isolation(self):
        self.raw[1, :, :, :, 3] *= np.where(self.index[:, 0] == 3, -1, 1)
        groups = self.tally()
        np.testing.assert_allclose(groups[1, :, 3, 1:6], 1 - groups[0, :, 3, 1:6])
        np.testing.assert_allclose(groups[1, :, :, 6:], groups[0, :, :, 6:])
        np.testing.assert_allclose(groups[1, :, 2], groups[0, :, 2])

    def test_invalid_probability_inputs(self):
        self.env[0] = [0.4, 0.7, 0.1]
        with self.assertRaises(ValueError):
            self.tally()
        self.env[0] = [0.4, 0.2, 0.1]
        self.policy[0, 3] = np.nan
        with self.assertRaises(ValueError):
            self.tally()
