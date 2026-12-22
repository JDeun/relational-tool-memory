"""R7374. Synthetic checks for world inversion, ties, and omitted operations."""

import unittest

import numpy as np
from rtm_repair_forward_counts import _decisions, counts, verify_extra


class ForwardCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7374)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2)), 8, axis=0))
        first = rng.choice([-1, 1], size=128)
        self.truth = np.stack((first, -first))
        self.raw = np.zeros((2, 4, 2, 128, 252), np.int8)
        self.passed = np.ones(2, bool)

    def tally(self):
        return counts(self.index, self.truth, self.raw, self.passed)

    def test_clean_and_damaged_history_and_observed_world(self):
        for observed in (0, 1):
            self.raw[0, :, observed, :, 5] = self.truth[observed]
            self.raw[1, :, observed, :, 5] = -self.truth[observed]
        # A sign is known for two receipt states. The others are ties.
        self.raw[:, 0, :, :, 1] = self.truth[0]
        self.raw[:, 1, :, :, 1] = self.truth[1]
        self.raw[:, 0, 0, :, 2] = self.truth[0]
        result = self.tally()
        self.assertEqual(result["groups"].shape, (2, 12, 8, 252))
        self.assertEqual(result["clean"].shape, (2, 4, 8, 252))
        for a, p in enumerate((0.25, 0.50, 0.70, 0.95)):
            w = (1 - p) / 3
            for b, e in enumerate((0.05, 0.2, 0.35, 0)):
                scores = (
                    result["groups"][:, 3 * a + b] if b < 3 else result["clean"][:, a]
                )
                np.testing.assert_allclose(scores[:, :, 0], 0.5)
                np.testing.assert_allclose(scores[:, :, 1], p + w)
                np.testing.assert_allclose(
                    scores[:, :, 2], 0.5 + (p * (1 - e) - w * e) / 4
                )
                np.testing.assert_allclose(scores[0, :, 5], 1 - e)
                np.testing.assert_allclose(scores[1, :, 5], e, atol=1e-14)

    def test_per_omission_direct_max_and_physical_check(self):
        for bit in (0, 1):
            y = self.truth[bit]
            self.raw[:, :, bit, :, 5] = y
            self.raw[:, :, bit, :, 4] = np.where(self.index[:, 0] == 3, 0, y)
            # Recompute the best direct method after omitting each operation.
            self.raw[:, :, bit, :, 6] = np.where(self.index[:, 0] < 4, y, 0)
            self.raw[:, :, bit, :, 251] = np.where(self.index[:, 0] >= 4, y, 0)
        self.passed[1] = False
        result = self.tally()
        self.assertEqual(result["gaps"].shape, (2, 9, 6))
        np.testing.assert_allclose(result["gaps"][:, 0, -1], 0.15)
        np.testing.assert_allclose(result["gaps"][:, 1:, -1], 0.3 * 3 / 7)
        np.testing.assert_allclose(result["gaps"][:, 0, 1], 0.3 / 8)
        np.testing.assert_allclose(result["gaps"][:, 4, 1], 0)
        np.testing.assert_array_equal(result["trust"], [[True, False], [False, False]])
        np.testing.assert_array_equal(result["internal"], [[True] * 4, [False] * 4])

    def test_inclusive_bars(self):
        groups = np.full((2, 12, 8, 252), 0.74)
        groups[..., 0] = 0.72
        groups[..., 5] = 0.75
        groups[1, ..., 0] += 1e-8
        groups[1, ..., 3] += 1e-8
        result = _decisions(groups, self.passed)
        np.testing.assert_array_equal(result["trust"], [[True, True], [False, True]])
        np.testing.assert_array_equal(
            result["internal"], [[True] * 4, [False, True, True, True]]
        )

    def test_direct_probe_ignores_background_and_receipt_signs(self):
        mass = np.zeros((7, 128, 4, 2), int)
        mass[:, :, 0, 0] = 10
        mass[:, :, 1, 1] = 1
        mass[3, :, 1, 1] += 3
        mass[6, :, 0, 0] += 3
        mass[6, 0, 1, 1] += 3
        self.raw[:, :, 0, :, 251] = -1
        self.raw[:, :, 1, :, 251] = 1
        self.raw[:, :, 1, 0, 251] = 0
        self.assertIsNone(verify_extra(mass, self.raw))
        self.raw[1, 3, 0, 3, 251] = 1
        with self.assertRaises(ValueError):
            verify_extra(mass, self.raw)

    def test_invalid_layout_and_vote(self):
        with self.assertRaises(ValueError):
            counts(self.index, self.truth, self.raw[..., :-1], self.passed)
        self.raw.flat[0] = 2
        with self.assertRaises(ValueError):
            self.tally()
