"""R7365. Verify exact choices against floating-point posterior probabilities."""

import unittest

import numpy as np
from rtm_repair_rulebatch_check import _decide, verify


def _posterior(n, bins, mode):
    p = np.repeat([0.25, 0.50, 0.70, 0.95], 9)
    e = np.tile(np.repeat([0.05, 0.20, 0.35], 3), 4)
    r = np.tile([0.0, 0.0, 1.0], 12)
    r[::3] = e[::3]
    prior = np.full_like(e, 0.5)
    prior[1::3] *= 1 - e[1::3]
    prior[2::3] *= e[2::3]
    if mode:
        prior *= r ** (mode - 1) * (1 - r) ** (3 - mode)
    w = (1 - p) / 3
    same = p * (1 - r) + w * r
    both = w * (1 - r) + p * r
    b, s = bins.T[:, :, None]
    likelihood = same ** (n - b - s) * both**b * (2 * w) ** s
    posterior = likelihood * prior
    posterior /= posterior.sum(1, keepdims=True)
    difference = np.stack(
        (p * (1 - r) - w * r, w * (1 - r) - p * r, w * (1 - 2 * r)), 1
    )
    return posterior @ difference


def _fixture():
    rng = np.random.default_rng(7365)
    bins = rng.permutation([(b, s) for b in range(16) for s in range(16 - b)])
    category = np.full((16, 4, 2), 3, np.int8)
    aligned = np.broadcast_to(np.arange(4)[:, None], category.shape).copy()
    for slot in range(15):
        for w, bit in np.ndindex(4, 2):
            target = (slot % 4) ^ bit
            category[slot, w, bit] = min(w ^ target, 2)
            aligned[slot, w, bit] = target
    old = {"category": category, "aligned": aligned, "bins": bins}
    state = np.full((4, 16, 4, 2, 136), -1, np.int8)
    for mode in range(4):
        eligible = set(range(15)) if mode == 0 else set(range(15)) - {0, 11}
        for slot in range(16):
            n = len(eligible - {slot})
            keep = bins.sum(1) <= n
            delta = _posterior(n, bins[keep], mode)
            for w, bit in np.ndindex(4, 2):
                values = state[mode, slot, w, bit]
                values[keep] = w
                if slot in eligible:
                    difference = delta[:, category[slot, w, bit]]
                    orientation = aligned[slot, w, bit]
                    reverse = [1, 0, 3, 2][orientation]
                    values[keep] = np.where(
                        difference > 1e-12,
                        orientation,
                        np.where(difference < -1e-12, reverse, w),
                    )
    return old, state


class RuleBatchCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.state = _fixture()

    def test_normalized_posterior_and_shared_reversal(self):
        self.assertIsNone(verify(self.old, self.state))
        self.assertEqual(_decide(0, 12, 0, 0), [-1, -1, -1, 0])
        self.assertEqual(_decide(0, 12, 0, 1), [1, -1, 1, 0])
        self.assertEqual(_decide(0, 0, 12, 3), [-1, -1, -1, 0])

    def test_mixed_references_exclude_shared_components(self):
        # A single reference reversal is impossible under either shared mode.
        # With no peers left, this leaves inspection error rates weighted by
        # their independent mixed-pair likelihood.
        e = np.array([0.05, 0.2, 0.35])
        r = np.average(e, weights=e * (1 - e))
        p = 0.6
        w = (1 - p) / 3
        margins = np.array([p * (1 - r) - w * r, w * (1 - r) - p * r, w * (1 - 2 * r)])
        np.testing.assert_array_equal(_decide(0, 0, 0, 2)[:3], np.sign(margins))

    def test_reference_slots_and_unresolved_slot_must_be_unchanged(self):
        last = np.flatnonzero(self.old["bins"].sum(1) == 13)[0]
        for slot in (0, 11, 15):
            bad = self.state.copy()
            bad[2, slot, 2, 1, last] ^= 1
            with self.assertRaises(AssertionError):
                verify(self.old, bad)
        bad = self.state.copy()
        bad[2, 1, 2, 1, last] = 99
        self.assertIsNone(verify(self.old, bad))

    def test_corrupted_reversal_and_histogram(self):
        bad = self.state.copy()
        j = np.flatnonzero((self.old["bins"] == [12, 0]).all(1))[0]
        bad[3, 2, 0, 0, j] ^= 1
        with self.assertRaises(AssertionError):
            verify(self.old, bad)
        bins = self.old["bins"].copy()
        bins[0] = bins[1]
        with self.assertRaises(ValueError):
            verify({**self.old, "bins": bins}, self.state)
