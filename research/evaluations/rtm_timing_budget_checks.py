"""R1128–29. Independent worst-case, prefix and symmetry checks."""

import unittest

import numpy as np
import rtm_timing_budget as trial


class Rolling(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1129)
        self.law = rng.dirichlet(np.ones(6), size=(9, 64)).reshape(9, 64, 3, 2)
        self.proposal = rng.random((9, 64))

    def test_prefix_actual_max(self):
        p = self.law[..., 1].sum(-1)
        q = self.law[..., 1] / self.law.sum(-1)
        for cap in (4, np.inf):
            pred, cost = trial.policy(self.law, self.proposal, cap)
            losses = (pred[..., None] - q) ** 2 - (p[..., None] - q) ** 2
            np.testing.assert_allclose(losses.max(-1), cost, atol=1e-14)
            self.assertTrue(
                np.all(cost.cumsum(-1) <= trial.eps * np.arange(1, 65) + 1e-12)
            )
            self.assertLessEqual(cost.max(), cap * trial.eps + 1e-12)

    def test_time_and_environment(self):
        full = trial.policy(self.law, self.proposal)
        part = trial.policy(self.law[2:3, :21], self.proposal[2:3, :21])
        for a, b in zip(full, part, strict=True):
            np.testing.assert_array_equal(a[2:3, :21], b)

    def test_saved(self):
        p = self.law[..., 1].sum(-1)
        p[:, -1] = self.proposal[:, -1]
        _, c = trial.policy(self.law, p)
        self.assertGreater(c.max(), 4 * trial.eps)
        np.testing.assert_array_equal(c[:, :-1], 0)

    def test_cap_and_symmetry(self):
        pred, cost = trial.policy(self.law, self.proposal, 1)
        other, c = trial.policy(self.law[..., ::-1], 1 - self.proposal, 1)
        np.testing.assert_allclose(pred + other, 1)
        np.testing.assert_allclose(cost, c, atol=1e-14)
        np.testing.assert_allclose(
            pred, trial.study.limit(self.law, self.proposal)[0]["direction"]
        )

    def test_symmetric_dual(self):
        law = np.array([[[0.5, 0], [0, 0.5], [0, 0]]])
        report = trial.bound(law)
        x = np.sqrt(0.25 + trial.eps) - 0.5
        self.assertAlmostEqual(report["dual"], x - x**2)
        self.assertAlmostEqual(report["fixed"], report["value"])
        self.assertAlmostEqual(trial.bound(law, 1)["value"], 0.25)

    def test_no_information(self):
        law = np.array([[[0.25, 0.25], [0.25, 0.25], [0, 0]]])
        self.assertEqual(trial.bound(law)["dual"], 0)
