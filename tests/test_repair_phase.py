"""Boundary tests for phase shifts and the precommitted recovery veto."""

import unittest

import numpy as np
import rtm_repair_phase_check as independent
import rtm_repair_phase_detail as detail


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((8, 64, 3, 2, 2, 11))
        self.rate = np.full((8, 64, 3), 0.25)

    def test_reversal_half_open(self):
        for i in range(2, 8):
            self.x[i, 17:42, i // 2 - 1] = 0.8
            self.x[i, 42:50, i // 2 - 1] = 0.2
        c, r = independent.assess(self.x, self.rate, 17, 42)
        self.assertEqual(c.shape, (6, 2, 2, 11))
        for j, target in enumerate(
            (0, (25 * 0.8 + 8 * 0.2) / (3 * 64), 0.8, 0.2, 0.8, 8 * 0.2 / 22)
        ):
            np.testing.assert_allclose(c[j], target)
        np.testing.assert_allclose(r, 0.25)

    def test_undeclared_spillover(self):
        self.x[3, 18, 2] = 0.5
        with self.assertRaises(ValueError):
            independent.assess(self.x, self.rate, 16, 40)

    def test_shifted_inspection(self):
        self.rate[:, 40] = 0.1
        self.rate[:, 41] = 0.4
        _, r = independent.assess(self.x, self.rate, 18, 41)
        np.testing.assert_allclose(r[3], 0.25 + 0.15 / 8)
        self.rate[4, 41, 1] = 0.6
        with self.assertRaises(ValueError):
            independent.assess(self.x, self.rate, 18, 41)

    def test_same_duration(self):
        _, d = detail.path.design.report()
        self.assertEqual(len(set(map(tuple, d["offsets"]))), 16)
        self.assertEqual(d["matched"].sum(), 4)
        np.testing.assert_array_equal(
            d["windows"][d["matched"]] @ [-1, 1], np.full(4, 24)
        )

    def test_primary_and_secondary_are_distinct(self):
        a = np.full((16, 2, 4, 6, 2, 2, 11), 0.4)
        a[:, :, 1, :2, ..., 0] = 0.39
        a[:, :, 1, 4, ..., 0] = 0.42
        d = detail.measure(a, np.full(a.shape[:4], 0.25))
        self.assertTrue(d["four_passed"].all())
        self.assertFalse(d["four_protected"].any())
        self.assertFalse(d["twelve_passed"].any())
