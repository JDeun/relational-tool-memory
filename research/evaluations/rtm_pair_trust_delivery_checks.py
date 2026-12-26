"""Analytical checks on the paired notice and correction channel."""

import unittest

import numpy as np
import rtm_pair_trust_delivery as delivery


class Delivery(unittest.TestCase):
    def test_signal_symmetry_and_probability(self):
        p = delivery.exact.distribution()
        np.testing.assert_allclose(p.sum(0), 1, rtol=0, atol=1e-12)
        self.assertEqual(p.shape, (8840, 2))
        table = p.reshape(-1, 8, 2)
        np.testing.assert_allclose(table[:, :, 0], table[:, ::-1, 1], atol=1e-14, rtol=0)

    def test_majority_choice(self):
        r = np.array([0.001, 0.04, 0.15, 0.51, 0.9, 0.99])
        for bit in (True, False):
            for rate in delivery.RATES:
                p, use = delivery.decision(r, bit, rate)
                np.testing.assert_array_equal(use, np.where(p == 0.5, r > 0.5, p > 0.5))

    def test_tied_correction_retains_original_majority(self):
        _, accept = delivery.decision(np.array([0.125, 0.875]), np.array([True, False]), 0.125)
        np.testing.assert_array_equal(accept, [False, True])

    def test_constant_conditionals_remove_value_of_verification(self):
        r = np.broadcast_to(np.array([0.1, 0.9])[:, None], (2, 8))
        truth = np.array([True, False])
        y = np.eye(2, 8)
        q = np.full_like(r, 0.125)
        results = delivery.integrated(r, truth, q, q, y, np.ones((1, 2)))
        for group in results.values():
            for rate in delivery.RATES:
                for key in ("soft", "gate", "hard"):
                    np.testing.assert_allclose(group[rate, key], group[rate, "ignore"], atol=1e-12, rtol=0)
