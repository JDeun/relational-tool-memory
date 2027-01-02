"""Synthetic replay by summing the actual losses for every flip and report."""

import unittest

import numpy as np
import rtm_discount_audit as audit


def _single(p):
    rates = np.array([0.0, 0.1, 0.2, 0.25, 0.4, 0.5])
    # Build the distribution of eight past trials independently by convolution.
    dist = np.array(
        [np.polynomial.polynomial.polypow([1 - r, r], 8) for r in rates[1:]]
    )
    dist = np.vstack([np.eye(9)[0], dist])
    by_count = np.average(rates[:, None] * dist, axis=0) / dist.mean(0)
    trust = np.linspace(0, 1, 101)[:, None]
    assumed = rates.mean() + trust * (by_count - rates.mean())
    assumed_cost = np.zeros_like(assumed)
    saving = np.zeros((101, 9, 6))
    prior = 0.75 * p + 0.25 * (1 - p)
    for reply in (0, 1):
        given_flip = (1 - assumed) if reply else assumed
        given_stable = 1 - given_flip
        forecast = (3 * given_stable * p + given_flip * (1 - p)) / (
            3 * given_stable + given_flip
        )
        for flip, weight in enumerate((0.75, 0.25)):
            y = 1 - p if flip else p
            # Brier risk difference conditional on the actual binary outcome.
            diff = y * ((1 - prior) ** 2 - (1 - forecast) ** 2)
            diff += (1 - y) * (prior**2 - forecast**2)
            assumed_cost += weight * diff * (given_flip if flip else given_stable)
            likelihood = rates if reply != flip else 1 - rates
            saving += weight * (diff[..., None] - 0.04) * likelihood
    saving[np.round(assumed_cost, 14) <= 0.04] = 0
    shared = (saving * dist.T).sum(axis=(1, 2)) / len(rates)
    independent = saving.mean(axis=-1) @ dist.mean(axis=0)
    return np.stack([shared, independent])


class DiscountAudit(unittest.TestCase):
    def setUp(self):
        self.p = np.ones((3, 2, 2, 2, 48))
        self.mask = np.zeros_like(self.p, dtype=bool)
        self.gain = np.zeros((2, 101, 3, 2, 2))

    def test_both_laws_all_discounts_and_original_mask(self):
        # The untouched, highly informative requests must never be purchased.
        for i, p in enumerate((0.0, 0.95, 0.25, 0.5, 0.125, 0.99)):
            cell = (i % 3, i // 3, i % 2)
            self.mask[cell][0, : i + 1] = True
            self.mask[cell][1, : i + 2] = True
            self.p[cell][0, : i + 1] = p
            self.p[cell][1, : i + 2] = 1 - p
            self.gain[(slice(None), slice(None), *cell)] = _single(p) * (2 * i + 3) / 96
        self.assertGreater(np.abs(self.gain[0] - self.gain[1]).max(), 1e-5)
        error = audit.verify(self.p, self.mask, self.gain)
        self.assertIsInstance(error, float)
        self.assertLess(error, 1e-13)
        self.gain[1, 37, 2, 1, 0] += 1e-11
        with self.assertRaises(ValueError):
            audit.verify(self.p, self.mask, self.gain)

    def test_empty_budget_and_tolerance(self):
        self.assertEqual(audit.verify(self.p, self.mask, self.gain), 0)
        self.gain[0, 100, 0, 1, 1] = 1e-12
        self.assertEqual(audit.verify(self.p, self.mask, self.gain), 1e-12)
        self.gain[0, 100, 0, 1, 1] = np.nextafter(1e-12, 1)
        with self.assertRaises(ValueError):
            audit.verify(self.p, self.mask, self.gain)

    def test_invalid_inputs(self):
        p, mask, gain = self.p, self.mask, self.gain
        for args in (
            (p[0], mask, gain),
            (p * np.nan, mask, gain),
            (p * 1.01, mask, gain),
            (p, mask.astype(int), gain),
            (p, ~mask, gain),
            (p, mask, gain[:, :-1]),
            (p, mask, gain + np.inf),
        ):
            with self.assertRaises(ValueError):
                audit.verify(*args)
