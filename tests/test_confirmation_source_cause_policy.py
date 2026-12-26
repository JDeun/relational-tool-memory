"""Synthetic enumeration and reduction tests for the dependent-error policy."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding_policy as previous
import rtm_carry_online_budget_confirmation_source_cause_policy as policy


def reference(u, posterior, price):
    joint = np.zeros((5, 2))
    for b, d, base, noise in product(range(2), repeat=4):
        y = base ^ d
        signal = y ^ noise
        mass = (
            posterior[2 * b + d]
            * (u[b] if base else 1 - u[b])
            * (0.12 if noise else 0.88)
        )
        joint[[0, 1 + b, 3 + signal], y] += mass
    forecast = joint[:, 1] / joint.sum(1)
    loss = joint[:, 0] * forecast**2 + joint[:, 1] * (1 - forecast) ** 2
    risks = np.array([loss[0], 0.015 + loss[1:3].sum(), price + loss[3:].sum()])
    return forecast, risks


class TestCausePolicy(unittest.TestCase):
    def test_exact_joint_enumeration(self):
        rng = np.random.default_rng(1)
        u = np.vstack((rng.random((7, 2)), [[0, 1], [1, 0], [1, 1]]))
        posterior = rng.dirichlet([0.9, 1.5, 1.3, 0.7], size=11)
        for price in (0.03, 0.16):
            table, risks, choice = policy.choose(u, posterior, price)
            self.assertEqual(table.shape, (11, 10, 5))
            self.assertEqual(risks.shape, (11, 10, 3))
            self.assertEqual(choice.shape, (11, 10))
            self.assertEqual(choice.dtype.kind, "i")
            for i, j in np.ndindex(11, 10):
                p, r = reference(u[j], posterior[i], price)
                np.testing.assert_allclose(table[i, j], p, atol=1e-14, rtol=0)
                np.testing.assert_allclose(risks[i, j], r, atol=1e-14, rtol=0)
                self.assertEqual(choice[i, j], r.argmin())

    def test_independent_errors_reduce_to_previous_policy(self):
        u = np.array([[0, 1], [0.5, 0.5], [0.1, 0.7], [1, 0], [0.94, 0.98]])
        settings = list(product([0.01, 0.35, 0.5], [0.01, 0.1, 0.5]))
        posterior = np.array(
            [[(1 - b) * (1 - d), (1 - b) * d, b * (1 - d), b * d] for b, d in settings]
        )
        for price in (0.03, 0.16):
            table, risks, choice = policy.choose(u, posterior, price)
            for i, (eps, drift) in enumerate(settings):
                for c in (0, 1):
                    old, r, action = previous.choose(u, eps, drift, price, c)
                    np.testing.assert_allclose(
                        table[i], old[:, [0, 1, 2, 3 + c, 4 - c]], atol=1e-14, rtol=0
                    )
                    np.testing.assert_allclose(risks[i], r, atol=1e-14, rtol=0)
                    np.testing.assert_array_equal(choice[i], action)

    def test_opposite_reliability_despite_equal_marginals(self):
        w = [[0.475, 0.025, 0.025, 0.475], [0.025, 0.475, 0.475, 0.025]]
        table, _, _ = policy.choose([[0, 1], [1, 0]], w, 0.03)
        np.testing.assert_allclose(table[:, :, 0], [[0.05, 0.95], [0.95, 0.05]])
        # Learning the link alone cannot reduce this symmetric uncertainty.
        np.testing.assert_allclose(table[..., 1], table[..., 0])
        np.testing.assert_allclose(table[..., 2], table[..., 0])

    def test_audit_can_inform_about_drift_even_with_identical_static_readouts(self):
        w = [[0.46, 0.04, 0.04, 0.46], [0.25] * 4]
        table, _, action = policy.choose([[1, 1]], w, 0.03)
        np.testing.assert_allclose(table[:, 0, 0], 0.5)
        np.testing.assert_allclose(table[:, 0, 1:3], [[0.92, 0.08], [0.5, 0.5]])
        np.testing.assert_array_equal(action[:, 0], [1, 2])

    def test_skip_on_tie_and_invalid_inputs(self):
        _, risk, action = policy.choose([[0.5, 0.5]], [[0.25] * 4], 0.25 - 0.88 * 0.12)
        self.assertEqual(risk[0, 0, 0], risk[0, 0, 2])
        self.assertEqual(action[0, 0], 0)
        args = [[[0.3, 0.7]], [[0.25] * 4], 0.03]
        for i, value in (
            (0, [0, 1]),
            (0, [[0.5, 2]]),
            (0, [[0.1, np.nan]]),
            (1, [0.25] * 4),
            (1, [[0.2] * 4]),
            (1, [[0.2, 0.3, 0.5, 0]]),
            (1, [[0.1, -0.1, 0.5, 0.5]]),
            (1, [[np.nan] * 4]),
            (2, [0.1]),
            (2, -0.1),
            (2, 1.01),
        ):
            with self.assertRaises(ValueError):
                policy.choose(*args[:i], value, *args[i + 1 :])


if __name__ == "__main__":
    unittest.main()
