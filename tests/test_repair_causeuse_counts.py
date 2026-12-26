"""Synthetic R7164 tests with no saved inputs, fitted models or results."""

import unittest

import numpy as np
from rtm_repair_causeuse_counts import totals


class CauseUseCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(164)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.bank = np.zeros((2, 4, 25, 128), np.int8)
        self.state = np.ones((17, 4, 2, 2, 2, 7, 16), np.int8)
        self.mass = np.zeros((2, 5, 5, 17))
        self.mass[0, :, :, 0] = 1
        self.mass[1, :, :, 16] = 1
        self.passed = np.ones(2, dtype=bool)

    def report(self):
        return totals(self.bank, self.state, self.mass, self.index, self.passed)

    def test_population_reference(self):
        self.bank[:] = self.rng.integers(-1, 2, size=self.bank.shape, dtype=np.int8)
        self.state[:] = self.rng.integers(0, 4, size=self.state.shape, dtype=np.int8)
        self.state[1:, ..., :5, :] = self.state[0, ..., :5, :]
        self.mass = self.rng.dirichlet(np.ones(17), size=(2, 5, 5))
        out = self.report()
        self.assertEqual(
            set(out), {"mean", "wrong", "delta", "leave", "accepted", "both"}
        )
        for key, shape in (
            ("mean", (5, 5, 2, 7, 25)),
            ("wrong", (5, 5, 7)),
            ("delta", (5, 2, 6)),
            ("leave", (8, 5, 2, 6)),
            ("accepted", (2, 6)),
            ("both", (6,)),
        ):
            self.assertEqual(out[key].shape, shape)
        # Enumerate scalar branch probabilities independently at selected
        # priors and persistence rates, then gather the final state per ticket.
        hits = np.where(self.bank == 0, 0.5, self.bank == self.truth)
        labels = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
        slots = 2 * self.index[:, 0] + self.index[:, 1]
        for i, j, prior in (
            (0, 1, [0.7, 0.1, 0.1, 0.1]),
            (1, 0, [1, 0, 0, 0]),
            (2, 2, [0.8, 0, 0.1, 0.1]),
            (3, 3, [0.5, 0.3, 0.1, 0.1]),
            (4, 4, [0, 0, 0.5, 0.5]),
        ):
            c = j / 4
            rates = np.zeros((2, 7, 25))
            wrong = np.zeros(7)
            for w, v, b, t in np.ndindex(4, 2, 2, 2):
                reply = (0.8, 0.2)[b] * ((1 - c) * (0.8, 0.2)[t] + c * (b == t))
                weight = prior[w] * 0.5 * reply
                if weight == 0:
                    continue
                for p in range(7):
                    ks = self.mass[p - 5, i, j] if p >= 5 else [1.0]
                    for k, prob in enumerate(ks):
                        final = self.state[k, w, v, b, t, p]
                        wrong[p] += weight * prob * (labels[final] < 0).mean()
                        selected = hits[:, final[slots], :, np.arange(128)]
                        rates[:, p] += weight * prob * selected.mean(0)
            np.testing.assert_allclose(out["wrong"][i, j], wrong, atol=1e-12, rtol=0)
            np.testing.assert_allclose(out["mean"][i, j], rates, atol=1e-12, rtol=0)

    def test_best_fixed_policy_after_persistence_average(self):
        self.bank[:, 0, 23] = self.truth
        for b, t in np.ndindex(2, 2):
            # Equal errors win 68% to 100%. First-call accuracy stays at
            # 80%, so the winner changes across the five scenarios.
            self.state[:, :, :, b, t, 2] = int(b != t)
            self.state[:, :, :, b, t, 3] = b
        # Both monitors get the same table. The blind monitor always draws
        # K=0, and the trusted one always draws K=16.
        self.state[16, ..., 5:, :] = 0
        out = self.report()
        np.testing.assert_array_equal(
            out["wrong"][0, :, 2], [0.32, 0.24, 0.16, 0.08, 0]
        )
        np.testing.assert_array_equal(out["wrong"][0, :, 3], 0.2)
        np.testing.assert_array_equal(out["mean"][:, :, :, 5, 23], 0.5)
        np.testing.assert_array_equal(out["mean"][:, :, :, 6, 23], 1)
        np.testing.assert_allclose(
            out["delta"][0, 0], [0.5, 0.08, 0.5, 0.5, 0.5, 0.5], atol=1e-14
        )
        self.assertTrue(out["both"].all())
        swapped = totals(
            self.bank, self.state, self.mass[::-1], self.index, self.passed
        )
        np.testing.assert_array_equal(
            swapped["mean"][:, :, :, :5], out["mean"][:, :, :, :5]
        )
        np.testing.assert_array_equal(
            swapped["mean"][:, :, :, 5], out["mean"][:, :, :, 6]
        )
        self.assertFalse(swapped["both"].any())

    def test_accuracy_and_wrong_rate_tolerances(self):
        # Every fixed policy is tied, with one wrong record. The trusted
        # monitor turns the two outcomes into a hit or a miss respectively.
        self.state[..., :6, :] = 2
        self.state[0, ..., 6, :] = 0
        self.bank[:, 0, 23] = self.truth
        self.bank[:, 1, 23] = -self.truth
        for eps, expected in ((0.0, True), (-0.5e-12, True), (-2e-12, False)):
            self.mass[1, :, :, 0] = 0.51 + eps
            self.mass[1, :, :, 16] = 0.49 - eps
            out = self.report()
            np.testing.assert_allclose(out["delta"], 0.01 + eps, atol=1e-15, rtol=0)
            np.testing.assert_array_equal(out["both"], expected)
        self.mass[1, :, :, 0] = 0.51
        self.mass[1, :, :, 16] = 0.49
        self.passed[0] = False
        np.testing.assert_array_equal(self.report()["accepted"].all(1), [False, True])

    def test_wrong_rate_limits_and_order_of_minimum(self):
        self.bank[:, 2, 23] = self.truth
        self.state[..., 6, :] = 2
        # Four slots have reversed records only when the two errors differ.
        # Seven always reverse. Two reverse with probability 0.9*0.2 under
        # the main prior, and the final three are always correct.
        self.state[..., 2, :] = 0
        self.state[..., 2, 4:11] = 1
        for b, t in np.ndindex(2, 2):
            self.state[:, :, :, b, t, 2, :4] = int(b != t)
        self.state[:, [0, 2, 3], :, 1, :, 2, 11:13] = 1
        self.state[..., 3, :] = 1 - self.state[..., 2, :]
        self.state[..., 4, :] = 3
        self.state[..., 5, :] = 0
        report = self.report()
        np.testing.assert_allclose(
            report["wrong"][0, :, 2], [0.54, 0.52, 0.5, 0.48, 0.46]
        )
        np.testing.assert_allclose(
            report["wrong"][0, :, 3], [0.46, 0.48, 0.5, 0.52, 0.54]
        )
        # Both fixed policies average 50% wrong. Taking a minimum before
        # averaging, or including the blind monitor, would reject this case.
        self.assertTrue(report["both"].all())
        self.state[..., 4, 0] = 0
        self.assertFalse(self.report()["accepted"].any())
        self.state[..., 4, 0] = 3
        self.state[..., 1, :] = 3
        self.assertFalse(self.report()["accepted"].any())

    def test_strict_leave_tolerance(self):
        self.bank[:, 0, 23] = self.truth
        self.state[..., 6, :2] = 0
        self.state[0, ..., 6, :] = 0
        for probability, accepted in ((1e-12, False), (4e-12, True)):
            self.mass[1, :, :, 0] = probability
            self.mass[1, :, :, 16] = 1 - probability
            result = self.report()
            np.testing.assert_allclose(result["leave"][0], probability / 2, atol=1e-15)
            np.testing.assert_array_equal(result["both"], accepted)

    def test_reselect_after_omission(self):
        self.state[..., 6, :] = 0
        self.state[..., 3, :] = 3
        self.bank[:, 0, 23] = self.truth
        for g, s in ((1, 1), (6, 3)):
            for reader in (0, 24, 23):
                self.bank[:, s, reader] = np.where(self.index[:, 0] == g, 0, self.truth)
            self.bank[:, s, 1 if g == 1 else 22] = np.where(
                self.index[:, 0] == g, 0, self.truth
            )
        out = self.report()
        np.testing.assert_array_equal(out["delta"], 1 / 16)
        np.testing.assert_array_equal(out["leave"][1], 0)
        np.testing.assert_array_equal(out["leave"][6, ..., [1, 3, 4, 5]], 0)
        np.testing.assert_array_equal(out["leave"][4], 1 / 14)
        self.assertFalse(out["both"].any())

    def test_reject_invalid_calibration_and_inputs(self):
        for x in (self.state, self.bank, self.index, self.mass):
            stored = x.flat[0]
            x.flat[0] = 101
            with self.assertRaises(ValueError):
                self.report()
            x.flat[0] = stored
        for policy in range(5):
            self.state[9, 1, 0, 0, 1, policy, 0] = 0
            with self.assertRaisesRegex(ValueError, "fixed policy"):
                self.report()
            self.state[9, 1, 0, 0, 1, policy, 0] = 1
        self.mass[1, 4, 2, 16] = np.nan
        with self.assertRaises(ValueError):
            self.report()
