"""R1605. Half-space geometry and matched supervision volume."""

import unittest

import rtm_carry_guard as trial
import torch


class GuardChecks(unittest.TestCase):
    def test_halfspace(self):
        g = torch.tensor([2.0, 1.0], dtype=torch.float64)
        h = torch.tensor([2.0, -1.0], dtype=torch.float64)
        z, changed = trial.project(h, g)
        self.assertTrue(changed)
        torch.testing.assert_close(z, torch.tensor([0.8, -1.6], dtype=torch.float64))
        self.assertAlmostEqual(float(z @ g), 0.0)
        self.assertTrue(z.norm() < h.norm())
        for v in (-g, torch.zeros_like(g)):
            same, changed = trial.project(h, v)
            self.assertFalse(changed)
            self.assertTrue(torch.equal(same, h))

    def test_sham(self):
        a = torch.zeros(128, 16)
        a[0] = 1
        a[4:6] = 1
        t, r = trial.masks(a, 17)
        self.assertTrue(torch.equal(t.sum((1, 2)), r.sum((1, 2))))
        self.assertFalse(torch.equal(t[0], r[0]))
        self.assertFalse(r[1].any())
        self.assertTrue(r[2].all())
        self.assertTrue(torch.equal(r, trial.masks(a, 17)[1]))
