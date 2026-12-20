"""Synthetic link-audit and sentinel decisions checked by latent-state enumeration."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding_policy as m


def reference(u, eps, drift, price, c):
    # Entries describe each observation and the final binary target.
    joint = np.zeros((5, 2))
    for bad, initial, flip, noise in product(range(2), repeat=4):
        weight = (
            (eps if bad else 1 - eps)
            * (u[bad] if initial else 1 - u[bad])
            * (drift if flip else 1 - drift)
            * (0.12 if noise else 0.88)
        )
        y = initial ^ flip
        bit = c ^ y ^ noise
        joint[[0, 1 + bad, 3 + bit], y] += weight
    p = joint[:, 1] / joint.sum(1)
    losses = joint[:, 0] * p**2 + joint[:, 1] * (1 - p) ** 2
    risks = np.array([losses[0], losses[1:3].sum() + 0.015, losses[3:].sum() + price])
    return p, risks


class TestBindingPolicy(unittest.TestCase):
    def test_conditional_forecasts_and_optimal_actions(self):
        rng = np.random.default_rng(8001)
        u = rng.uniform(size=(12, 7, 2))
        eps = rng.uniform(0.02, 0.5, (12, 1))
        drift = rng.uniform(0, 0.5, (7,))
        price = rng.uniform(0.01, 0.18, (12, 7))
        c = rng.integers(2, size=(12, 1))
        table, risks, action = m.choose(u, eps, drift, price, c)
        self.assertEqual(table.shape, (12, 7, 5))
        self.assertEqual(risks.shape, (12, 7, 3))
        self.assertEqual(action.shape, (12, 7))
        for i, j in np.ndindex(12, 7):
            p, r = reference(u[i, j], eps[i, 0], drift[j], price[i, j], c[i, 0])
            np.testing.assert_allclose(table[i, j], p, rtol=0, atol=1e-14)
            np.testing.assert_allclose(risks[i, j], r, rtol=0, atol=1e-14)
            self.assertEqual(action[i, j], r.argmin())

    def test_link_audit_and_no_check_at_an_exact_tie(self):
        u = [[1, 0], [0, 1], [1, 0], [0.5, 0.5]]
        table, risks, action = m.choose(u, [0.5, 0, 0.5, 0], 0, [0, 0, 1, 0], 0)
        np.testing.assert_array_equal(action, [1, 0, 1, 2])
        np.testing.assert_array_equal(risks[1], [0, 0.015, 0])
        np.testing.assert_array_equal(table[0, :3], [0.5, 1, 0])
        np.testing.assert_array_equal(table[1, :3], [0, 0, 1])
        np.testing.assert_array_equal(
            m.resolve(table, action, [0, -1, 1, -1], [-1, -1, -1, 1]), [1, 0, 0, 0.88]
        )

    def test_total_drift_erases_link_information_but_not_current_signal(self):
        u = [[1, 0], [0.1, 0.7], [0.3, 0.9]]
        table, risks, action = m.choose(u, [0.5, 0.25, 0], 0.5, 0.02, [0, 1, 0])
        np.testing.assert_allclose(table[:, :3], 0.5)
        np.testing.assert_allclose(risks[:, 0], 0.25)
        np.testing.assert_allclose(risks[:, 1], 0.265)
        np.testing.assert_allclose(risks[:, 2], 0.02 + 0.88 * 0.12)
        np.testing.assert_array_equal(action, 2)
        np.testing.assert_allclose(m.resolve(table, action, -1, 1), [0.88, 0.12, 0.88])

    def test_orientation_only_swaps_raw_bit_posteriors(self):
        u = np.array([0.75, 0.2])
        t, r, a = m.choose(u, 0.2, 0.05, 0.01, 0)
        z, s, b = m.choose(u, 0.2, 0.05, 0.01, 1)
        np.testing.assert_array_equal(z, t[[0, 1, 2, 4, 3]])
        np.testing.assert_array_equal(r, s)
        self.assertEqual(a, b)
        self.assertEqual(a, 2)
        self.assertEqual(m.resolve(t, a, -1, 0), m.resolve(z, b, -1, 1))

    def test_ignore_unused_feedback_and_reject_missing_selected_feedback(self):
        table, _, _ = m.choose([[0.7, 0.2]] * 3, 0.25, 0.04, 0.01, 1)
        action = [0, 1, 2]
        partial = m.resolve(table, action, [-1, 1, -1], [-1, -1, 0])
        for value in (0, 1):
            full = m.resolve(table, action, [value, 1, value], [value, value, 0])
            np.testing.assert_array_equal(partial, full)
        for bad, bit in ((-1, 0), (1, -1), ([1, -1, 1], 0), (0, [1, 1, -1])):
            with self.assertRaises(ValueError):
                m.resolve(table, action, bad, bit)
        np.testing.assert_array_equal(m.resolve(table, 0, -1, -1), table[:, 0])

    def test_invalid_probabilities_and_codes(self):
        args = [[0.2, 0.1], 0.1, 0.2, 0.01, 0]
        for i, value in (
            (0, [0.1]),
            (0, [0, np.nan]),
            (0, [-0.1, 1]),
            (1, 0.501),
            (2, -0.001),
            (3, np.inf),
            (3, 1.1),
            (4, 0.0),
            (4, 2),
        ):
            with self.assertRaises(ValueError):
                m.choose(*args[:i], value, *args[i + 1 :])
        table, _, _ = m.choose(*args)
        for action, bad, bit in ((3, 0, 1), (-1, 0, 1), (0, 0.2, 1), (0, -1, 2)):
            with self.assertRaises(ValueError):
                m.resolve(table, action, bad, bit)
        with self.assertRaises(ValueError):
            m.resolve(table[:4], 0, -1, -1)


if __name__ == "__main__":
    unittest.main()
