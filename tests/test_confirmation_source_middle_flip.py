"""R5660 synthetic cases for flipped histories, response decisions and recovery."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_middle_flip as m


class TestMiddleFlip(unittest.TestCase):
    def setUp(self):
        self.grid = np.array(list(product(range(33), range(9), range(9))), np.uint8)
        self.p = np.full((64, 10, len(self.grid)), 0.5)
        self.fitted = np.tile([0.25, 0.75], (64, 1))
        self.law = np.zeros((len(self.grid), 3, 2))
        self.law[0, 0, 0] = 0.125
        self.law[72, 1, 1] = 0.25
        self.law[36, 2, 1] = 0.5
        self.law[-1, 1, 0] = 0.125

    def run_audit(self, cost=0.0015):
        return m.audit(self.grid, self.p, self.fitted, self.law, cost)

    def test_weighted_changes_and_exact_inequality(self):
        self.p[:, 0, 0] = 0
        self.p[:, 1, -1] = 1
        self.p[:, 2, 72] = np.nextafter(0.5, 1.0)
        self.p[:, 3, 36] = 0
        self.p[:, 4, 1] = 0
        self.fitted[-1] = [0.49, 0.51]
        self.p.flags.writeable = False
        wrong, changed = self.run_audit()
        self.assertEqual(wrong.shape, self.p.shape)
        self.assertFalse(np.shares_memory(wrong, self.p))
        expected = np.zeros((64, 10, 2))
        expected[:, 0, :] = 0.375
        expected[:, 1, :] = 0.125
        expected[:, 2, 0] = 0.375
        expected[-1, :, 1] = 0
        np.testing.assert_array_equal(changed, expected)
        self.assertEqual(wrong[0, 0, 72], 0)
        self.assertEqual(wrong[0, 1, -73], 1)
        self.assertEqual(wrong[0, 3, 36], 0)
        self.assertEqual(wrong[0, 4, 73], 0)

    def test_tie_is_no_probe(self):
        self.p[:, :, 0] = 0
        _, tied = self.run_audit(1 / 16)
        _, below = self.run_audit(np.nextafter(1 / 16, 0.0))
        np.testing.assert_array_equal(tied[..., 0], 0.375)
        np.testing.assert_array_equal(tied[..., 1], 0)
        np.testing.assert_array_equal(below[..., 1], 0.375)

    def test_all_rows_and_recovery_on_noncontiguous_input(self):
        rng = np.random.default_rng(74)
        self.p = rng.random((64, len(self.grid), 10)).swapaxes(1, 2)
        self.law = rng.random(self.law.shape)
        self.law /= self.law.sum()
        self.fitted[:, 0] = rng.uniform(0.01, 0.4, 64)
        self.fitted[:, 1] = rng.uniform(0.6, 0.99, 64)
        wrong, changed = self.run_audit()
        restored, repeated = m.audit(self.grid, wrong, self.fitted, self.law, 0.0015)
        np.testing.assert_array_equal(restored, self.p)
        np.testing.assert_array_equal(changed, repeated)
        intended = self.p.reshape(64, 10, 33, 9, 9)[:, :, :, ::-1]
        np.testing.assert_array_equal(wrong.reshape(intended.shape), intended)
        mass = self.law.sum((1, 2))
        np.testing.assert_allclose(changed[..., 0], mass[self.grid[:, 1] != 4].sum())
        for i, j in ((0, 9), (22, 0), (63, 7)):
            low, high = self.fitted[i]
            p = self.p[i, j]
            yes = low + (high - low) * p
            # Independent posterior-variance form of the value of one check.
            gain = (
                yes * (p * high / yes - p) ** 2
                + (1 - yes) * (p * (1 - high) / (1 - yes) - p) ** 2
            )
            probe = (gain > 0.0015).reshape(33, 9, 9)
            expected = mass[(probe != probe[:, ::-1]).ravel()].sum()
            self.assertAlmostEqual(changed[i, j, 1], expected, places=13)

    def test_reject_invalid_inputs(self):
        args = [self.grid, self.p, self.fitted, self.law, 0.0015]
        for j, value in (
            (0, self.grid[::-1]),
            (0, self.grid.astype(float)),
            (1, self.p[:, :-1]),
            (1, self.p.astype(np.float32)),
            (2, self.fitted[:, ::-1]),
            (2, self.fitted[:1]),
            (2, np.full_like(self.fitted, np.nan)),
            (3, 2 * self.law),
            (3, self.law[:, 0]),
            (4, -0.01),
            (4, [0.0015]),
        ):
            with self.subTest(argument=j), self.assertRaises(ValueError):
                m.audit(*args[:j], value, *args[j + 1 :])
        self.p[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.run_audit()


if __name__ == "__main__":
    unittest.main()
