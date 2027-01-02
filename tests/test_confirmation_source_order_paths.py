import unittest
from itertools import product

import numpy as np
from rtm_carry_online_budget_confirmation_source_order_paths import (
    enumerate_paths,
    events,
)
from rtm_carry_online_budget_confirmation_source_order_temporal_controls import (
    filtering,
)

CATALOG = np.array(list(product((0, 1), repeat=6)), dtype=np.int8).reshape(64, 2, 3)


class OrderPaths(unittest.TestCase):
    def test_path_masses_and_final_filter(self):
        catalog = np.random.default_rng(42).permutation(CATALOG)
        for rate in (0, 1 / 8, 0.35, 0.5, 0.9, 1):
            joint = enumerate_paths(catalog, rate)
            self.assertEqual(joint.shape, (16, 64))
            self.assertEqual(joint.dtype, np.float64)
            self.assertAlmostEqual(joint.sum(), 1)
            self.assertTrue((joint >= 0).all())
            for i, path in enumerate(product((0, 1), repeat=4)):
                switches = sum(path[t] != path[t + 1] for t in range(3))
                prior = 0.5 * rate**switches * (1 - rate) ** (3 - switches)
                self.assertAlmostEqual(joint[i].sum(), prior)
            # Odd path indices are precisely the paths ending in state one.
            self.assertAlmostEqual(joint[1::2].sum(), 0.5)
            if rate != 1:
                posterior = joint[1::2].sum(axis=0) / joint.sum(axis=0)
                np.testing.assert_allclose(
                    posterior, filtering(catalog, rate), rtol=0, atol=1e-14
                )

    def test_constant_state_pair_probabilities(self):
        mass = enumerate_paths(CATALOG, 0)
        np.testing.assert_array_equal(mass[0], np.full(64, 1 / 128))
        np.testing.assert_array_equal(mass[1:15], 0)
        np.testing.assert_array_equal(mass[15].reshape(8, 8), np.eye(8) / 16)

    def test_all_joint_flips_preserve_mass_but_time_reversal_need_not(self):
        mass = enumerate_paths(CATALOG, 1 / 8)
        for mask in product((0, 1), repeat=3):
            changed = CATALOG ^ np.array(mask)
            np.testing.assert_array_equal(enumerate_paths(changed, 1 / 8), mass)
        reversed_mass = enumerate_paths(CATALOG[:, :, ::-1], 1 / 8)
        # Event-three mismatch versus event-one mismatch given identical counts.
        self.assertLess(mass[1::2, 1].sum(), reversed_mass[1::2, 1].sum())

    def test_event_order_and_shared_or_independent_flips(self):
        prob, moved, yes, active = events()
        self.assertEqual(prob.shape, (2, 12))
        self.assertEqual(moved.shape, (12, 2))
        self.assertEqual(yes.shape, (12,))
        self.assertEqual(active.shape, (12,))
        np.testing.assert_allclose(prob.sum(axis=1), 1)
        np.testing.assert_allclose(prob.reshape(2, 3, 4).sum(axis=2), 1 / 3)
        np.testing.assert_allclose(prob[0], 1 / 12)
        np.testing.assert_array_equal(np.flatnonzero(prob[1]), [0, 3, 4, 7, 8, 11])
        np.testing.assert_array_equal(np.flatnonzero(yes), [8, 9])
        np.testing.assert_array_equal(np.flatnonzero(active), np.arange(4, 12))
        np.testing.assert_array_equal(np.flatnonzero(moved[:, 0]), [8, 10])
        np.testing.assert_array_equal(np.flatnonzero(moved[:, 1]), [9, 11])
        np.testing.assert_allclose(prob @ active, 2 / 3)
        np.testing.assert_allclose(prob @ yes, 1 / 6)
        np.testing.assert_allclose(prob @ moved, 1 / 6)
        np.testing.assert_allclose(prob @ (yes & moved[:, 0]), [1 / 12, 1 / 6])

    def test_joint_event_margins_and_oracle_losses(self):
        prob, moved, yes, active = events()
        active_prob = prob[:, active] / (prob @ active)[:, None]
        for state in (0, 1):
            w = active_prob[state]
            outcome = moved[active].astype(float)
            prior = w @ outcome
            np.testing.assert_allclose(prior, [0.25, 0.25])
            no_probe = w @ ((outcome - prior) ** 2).sum(axis=1)
            self.assertAlmostEqual(no_probe, 3 / 8)
            check_cost = 0.06
            for branch in (yes[active], ~yes[active]):
                pred = w[branch] @ outcome[branch] / w[branch].sum()
                check_cost += w[branch] @ ((outcome[branch] - pred) ** 2).sum(axis=1)
            self.assertAlmostEqual(check_cost, 0.06 + (1 / 6 if state else 1 / 3))

    def test_reject_bad_inputs(self):
        for rate in (-0.1, 1.1, True, np.nan, "0.5"):
            with self.assertRaises(ValueError):
                enumerate_paths(CATALOG, rate)
        for catalog in (CATALOG[:63], CATALOG * 2, np.zeros_like(CATALOG)):
            with self.assertRaises(ValueError):
                enumerate_paths(catalog, 1 / 8)
