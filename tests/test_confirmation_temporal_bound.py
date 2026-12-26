import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_temporal_bound as s
import torch


class Ceiling(unittest.TestCase):
    def test_all_interpolations(self):
        rng = np.random.default_rng(100)
        a = rng.random((3, 120))
        p = rng.random(120)
        y = rng.integers(2, size=120)
        keep = rng.random(120) > 0.3
        top, d = s.bound(a, p, y, keep)
        np.testing.assert_array_equal(top[:, ~keep], a[:, ~keep])
        np.testing.assert_allclose(d, ((a - y) ** 2 - (p - y) ** 2)[:, keep])
        for t in np.linspace(0, 1, 101):
            f = np.where(keep, a + t * (p - a), a)
            self.assertTrue(((f - y) ** 2 >= (top - y) ** 2 - 1e-14).all())

    def test_both_directions_and_tie(self):
        a = np.array([[0.2, 0.9, 0.7, 0.2]])
        p = np.array([0.6, 0.7, 0.7, 0.6])
        y = np.array([1, 0, 1, 0])
        top, d = s.bound(a, p, y, np.ones(4, bool))
        np.testing.assert_array_equal(top, [[0.6, 0.7, 0.7, 0.2]])
        np.testing.assert_array_equal(np.sign(d), [[1, 1, 0, -1]])
        for bad in (np.ones(4) * 0.5, np.full(4, np.nan)):
            with self.assertRaises(ValueError):
                s.bound(a, p, bad, np.ones(4, bool))
        with self.assertRaises(ValueError):
            s.bound(a, 2 * p, y, np.ones(4, bool))

    def test_raw_control(self):
        x = torch.zeros(3, 2, 2, 2, 16, dtype=torch.float64)
        x[:, :, :, 1, 10] = 3
        features = (*[torch.zeros(3, 2, 32)] * 3, *s.s.trust.controls(x))
        views = list(s.designs(torch.zeros(3, 2, 7), features))
        self.assertEqual(len(views), 8)
        for j in (3, 4):
            self.assertTrue((views[j][..., 9] == 3).all())
        self.assertTrue((views[4][..., 17] == 1).all())
        self.assertTrue((views[3][..., 17] == 0).all())
        self.assertTrue((views[5][..., 9] < 1).all())
        features[-1][..., 40] = 4
        with self.assertRaises(ValueError):
            s.designs(torch.zeros(3, 2, 7), features)
