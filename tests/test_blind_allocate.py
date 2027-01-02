"""The shared inspection decision cannot condition on its future result."""

import unittest

import numpy as np
import rtm_blind_allocate as p


class AllocationTests(unittest.TestCase):
    def test_choose_using_expected_value(self):
        costs = np.full((2, 10, 2, 4, 192, 4), 0.4)
        costs[:, 2, 0] = 0.10
        costs[:, 2, 1] = 0.65
        a = p.decide(costs, np.full((2, 48), 0.8))
        self.assertTrue(a["gate"][:, 1, :, :2].all())
        self.assertFalse(a["gate"][:, 1, :, 2:4].any())
        self.assertFalse(a["gate"][:, 0].any())
        np.testing.assert_allclose(96 * a["priority"].sum(), 80)
        costs[:, 7, :, :, :, 2:] = 0.55
        b = p.decide(costs, np.full((2, 48), 0.8))
        np.testing.assert_allclose(b["priority"], [0, 0, 5 / 12, 5 / 12])

    def test_tie_prefers_local(self):
        a = np.full((2, 10, 2, 4, 192, 4), 0.5)
        a[:, 0] = (7 * 0.5 + 0.12) / 8 - 0.06 / 8
        self.assertFalse(p.decide(a, np.full((2, 48), 0.25))["gate"].any())
        with self.assertRaises(ValueError):
            p.decide(a, np.full((2, 48), 1.2))
