import unittest

import rtm_repair_memodaydory_ovenbird as m
import torch


class Recovery(unittest.TestCase):
    def setUp(self):
        self.axes = torch.eye(8, dtype=m.D)[:3]
        u, v, w = self.axes
        self.mats = torch.stack([torch.outer(u, z) + torch.outer(z, u) for z in (v, w)])

    def test_direction(self):
        unit, gap = m.spectral(self.mats)
        self.assertEqual(gap, 1.0)
        self.assertEqual(float((unit @ self.axes[0]).abs()), 1.0)

    def test_signs(self):
        u = self.axes[0]
        fits = m.fit(self.mats, u[None], 1, -u)
        for z in fits.values():
            self.assertTrue(torch.equal(z, self.axes))

    def test_moment(self):
        u, v, w = self.axes
        x = (
            torch.stack((torch.stack((u, v)), torch.stack((u, -w))))
            * (2 * m.A * m.B) ** 0.5
        )
        reports = m.BASE.rho * torch.tensor([1.0, -1.0], dtype=m.D)
        law = m.BASE._replace(c=(0.5, 0.5, 0.0))
        got = m.moments(x, torch.ones(2, dtype=m.D), reports, law)
        self.assertTrue(torch.allclose(got, self.mats, atol=1e-12, rtol=0))
