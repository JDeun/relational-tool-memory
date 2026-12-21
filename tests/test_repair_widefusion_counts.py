"""Synthetic R7185 checks against direct enumeration of calibration and errors."""

import unittest

import numpy as np
from rtm_repair_widefusion_counts import totals


class WideFusionCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7185)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.state = np.ones((17, 4, 2, 2, 2, 7, 16), np.int8)
        self.bank = np.zeros((2, 4, 44, 128), np.int8)
        self.mass = np.zeros((2, 5, 5, 17))
        self.mass[0, :, :, 0] = 1
        self.mass[1, :, :, 16] = 1
        self.passed = np.ones(2, bool)

    def report(self):
        return totals(self.bank, self.state, self.mass, self.index, self.passed)

    def test_scalar_error_probabilities_and_calibration(self):
        self.bank[:] = self.rng.integers(-1, 2, size=self.bank.shape)
        self.state[:] = self.rng.integers(0, 4, size=self.state.shape)
        self.state[1:, ..., :5, :] = self.state[0, ..., :5, :]
        self.mass[:] = self.rng.dirichlet(np.ones(17), size=(2, 5, 5))
        result = self.report()
        self.assertEqual(set(result), {"mean", "delta", "leave", "accepted", "both"})
        for name, shape in (
            ("mean", (5, 5, 2, 7, 44)),
            ("delta", (5, 2, 5)),
            ("leave", (8, 5, 2, 5)),
            ("accepted", (2, 5)),
            ("both", (5,)),
        ):
            self.assertEqual(result[name].shape, shape)
        hits = np.where(self.bank == 0, 0.5, self.bank == self.truth)
        slot = 2 * self.index[:, 0] + self.index[:, 1]
        for prior, j, weights in (
            (0, 1, [0.7, 0.1, 0.1, 0.1]),
            (1, 4, [1, 0, 0, 0]),
            (2, 0, [0.8, 0, 0.1, 0.1]),
            (3, 2, [0.5, 0.3, 0.1, 0.1]),
            (4, 3, [0, 0, 0.5, 0.5]),
        ):
            c = j / 4
            expected = np.zeros((2, 7, 44))
            for w, v, b, t in np.ndindex(4, 2, 2, 2):
                probability = (
                    weights[w]
                    / 2
                    * (0.8, 0.2)[b]
                    * ((1 - c) * (0.8, 0.2)[t] + c * (t == b))
                )
                if probability == 0:
                    continue
                for p in range(7):
                    distribution = self.mass[p - 5, prior, j] if p >= 5 else (1,)
                    for k, pk in enumerate(distribution):
                        rows = self.state[k, w, v, b, t, p, slot]
                        expected[:, p] += (
                            probability * pk * hits[:, rows, :, np.arange(128)].mean(0)
                        )
            np.testing.assert_allclose(
                result["mean"][prior, j], expected, atol=1e-12, rtol=0
            )

    def test_persistence_averaged_before_optimization(self):
        # Comparing error agreement with an 80% choice changes the winner
        # when c changes. Their means are 84% and 80%, respectively.
        self.bank[:, 0, [0, 1, 23, 24, 43]] = self.truth
        for b, t in np.ndindex(2, 2):
            self.state[:, :, :, b, t, 2] = int(b != t)
            self.state[:, :, :, b, t, 3] = b
        self.state[16, ..., 6, :] = 2
        self.bank[:, 2, 0] = self.truth
        result = self.report()
        np.testing.assert_allclose(
            result["delta"][0, 0], [0.5, 0.5, 0.5, 0.08, 0.08], atol=1e-15
        )
        self.assertTrue(result["both"].all())

    def test_direct_membership_and_policy_scope(self):
        self.state[..., 6, :] = 0
        self.bank[:, 0, 0] = self.truth
        for r in (1, 22, 25, 43):
            self.bank[:, 0, r] = self.truth
            np.testing.assert_array_equal(
                self.report()["both"], [True, True, False, False, True]
            )
            self.bank[:, 0, r] = 0
        self.bank[:, 1, 25] = self.truth
        np.testing.assert_array_equal(
            self.report()["both"], [True, True, True, False, True]
        )
        self.bank[:, 1, 25] = 0
        for r, column in ((23, 1), (24, 0)):
            self.bank[:, 0, r] = self.truth
            expected = np.array([True, True, True, True, False])
            expected[column] = False
            np.testing.assert_array_equal(self.report()["both"], expected)
            self.bank[:, 0, r] = 0

    def test_reselect_after_removal(self):
        self.state[..., 6, :] = 0
        self.bank[:, 0, 0] = self.truth
        for g, reader in ((3, 1), (5, 43)):
            response = np.where(self.index[:, 0] == g, 0, self.truth)
            self.bank[:, 0, reader] = response
            self.bank[:, 0, 23 if g == 3 else 24] = response
        result = self.report()
        np.testing.assert_allclose(result["delta"], 1 / 16)
        np.testing.assert_allclose(result["leave"][3, ..., 2:], 0)
        np.testing.assert_allclose(result["leave"][5, ..., 2:], 0)
        np.testing.assert_allclose(result["leave"][1], 1 / 14)
        self.assertFalse(result["both"].any())

    def test_thresholds_and_restoration(self):
        self.state[0, ..., 6, :] = 0
        self.bank[:, 0, 0] = self.truth
        self.bank[:, 1, 0] = -self.truth
        for eps, passed in ((0, True), (-0.5e-12, True), (-2e-12, False)):
            self.mass[1, :, :, 0] = 0.51 + eps
            self.mass[1, :, :, 16] = 0.49 - eps
            result = self.report()
            np.testing.assert_allclose(result["delta"], 0.01 + eps, atol=1e-15, rtol=0)
            np.testing.assert_array_equal(result["both"], passed)
        self.state[..., 6, :2] = 0
        for eps, passed in ((0.5e-12, False), (2e-12, True)):
            self.mass[1, :, :, 0] = 0.5 + eps
            self.mass[1, :, :, 16] = 0.5 - eps
            np.testing.assert_array_equal(self.report()["both"], passed)
        self.passed[0] = False
        np.testing.assert_array_equal(self.report()["accepted"].all(1), [False, True])

    def test_invalid_calibration_and_responses(self):
        for reader in (0, 24, 25, 43):
            self.bank[1, 3, reader, 0] = 2
            with self.assertRaises(ValueError):
                self.report()
            self.bank[1, 3, reader, 0] = 0
        self.state[16, 1, 0, 0, 0, 4, 0] = 0
        with self.assertRaisesRegex(ValueError, "fixed policy"):
            self.report()
