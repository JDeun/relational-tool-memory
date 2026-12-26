"""Exhaustive synthetic reference for the conditional-moment replay."""

import unittest
from itertools import product

import numpy as np
import rtm_noisy_audit as audit

ERRORS = np.array([0, 0.1, 0.2, 0.25, 0.4, 0.5])


def histories():
    weights = np.zeros((2, 9, 6))
    for sequence in product((False, True), repeat=8):
        k = sum(sequence)
        likelihood = np.where(np.array(sequence)[:, None], ERRORS, 1 - ERRORS).prod(0)
        weights[0, k] += likelihood / 6
        weights[1, k] += likelihood.mean() / 6
    return weights


def fixture():
    rng = np.random.default_rng(5909)
    p = rng.uniform(size=(3, 2, 2, 2, 48))
    y = rng.integers(2, size=(3, 48), dtype=np.uint8)
    truth = np.stack([y, 1 - y], axis=1)
    truth = np.stack([truth, 1 - truth], axis=2)
    stable = histories()[0]
    past = (stable @ ERRORS) / stable.sum(1)
    rate = np.zeros((6, 9, 6))
    rate[2] = ERRORS.mean()
    rate[3:5] = past[:, None]
    rate[5] = ERRORS
    mask = np.zeros((*rate.shape, *p.shape), dtype=bool)
    for method, k, j in np.ndindex(6, 9, 6):
        if method == 0:
            continue
        # Pick at most twelve eligible observations per row, with the same
        # selections under the full-trust and update-only policies.
        r = 0 if method == 3 else rate[method, k, j]
        w = 0.25 + 0.5 * r
        value = (2 * p - 1) ** 2 * (0.1875 * (1 - 2 * r)) ** 2 / (w * (1 - w))
        keep = np.argsort(-value, axis=-1)[..., :12]
        row = mask[method, k, j]
        np.put_along_axis(row, keep, True, axis=-1)
        row &= value > 0.04
    return p, mask, rate, truth


def enumerate_reports(p, mask, rate, truth):
    weights = histories()
    loss = np.zeros((2, 6, *p.shape))
    for method, k, j in np.ndindex(6, 9, 6):
        active = mask[method, k, j]
        assumed, actual = rate[method, k, j], ERRORS[j]
        for f, bit in product((0, 1), repeat=2):
            chance = (0.25 if f else 0.75) * (1 - actual if bit == f else actual)
            numer = 0.25 * (1 - assumed if bit else assumed)
            other = 0.75 * (assumed if bit else 1 - assumed)
            posterior = np.where(active, numer / (numer + other), 0.25)
            estimate = (1 - posterior) * p + posterior * (1 - p)
            error = estimate - truth[:, None, None, :, f, :]
            cost = chance * (error**2 + 0.04 * active)
            for regime in range(2):
                loss[regime, method] += weights[regime, k, j] * cost
    grouped = np.split(loss.mean(axis=-2), 12, axis=-1)
    return np.stack([block.mean(axis=-1) for block in grouped], axis=-1)


class NoisyAuditTest(unittest.TestCase):
    def test_history_count_law(self):
        weights = audit._history()
        np.testing.assert_allclose(weights, histories(), atol=1e-15, rtol=0)
        np.testing.assert_allclose(weights.sum((1, 2)), 1)
        np.testing.assert_allclose(weights.sum(1), 1 / 6)
        np.testing.assert_array_equal(weights[0, 1:, 0], 0)
        self.assertTrue((weights[1, 1:, 0] > 0).all())

    def test_explicit_bayes_all_histories(self):
        p, mask, rate, y = fixture()
        reference = enumerate_reports(p, mask, rate, y)
        self.assertLess(audit.verify(p, mask, rate, reference, y), 1e-13)
        self.assertGreater(abs(reference[0, 4] - reference[1, 4]).max(), 1e-4)
        with self.assertRaises(ValueError):
            audit.verify(p, mask, rate, reference[::-1], y)
        reference[1, 2, 1, 0, 1, 9] += 2e-12
        with self.assertRaises(ValueError):
            audit.verify(p, mask, rate, reference, y)

    def test_uninformative_report_only_adds_fee(self):
        p, mask, rate, y = fixture()
        p.fill(0.5)
        rate.fill(0.5)
        mask.fill(False)
        mask[1:, ..., ::4] = True
        expected = np.full((2, 6, 3, 2, 2, 12), 0.26)
        expected[:, 0] = 0.25
        self.assertLess(audit.verify(p, mask, rate, expected, y), 1e-13)

    def test_invalid_contracts(self):
        p, mask, rate, y = fixture()
        loss = np.full((2, 6, 3, 2, 2, 12), 0.25)
        for index, bad in enumerate(
            (
                p.astype(int),
                np.ones_like(mask),
                np.full_like(rate, 0.51),
                np.full_like(loss, np.nan),
                np.full_like(y, 2),
            )
        ):
            args = [p, mask, rate, loss, y]
            args[index] = bad
            with self.subTest(index=index), self.assertRaises(ValueError):
                audit.verify(*args)
