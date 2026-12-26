import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_probability_projection as m
import torch


class Projection(unittest.TestCase):
    def test_properties(self):
        g = torch.Generator().manual_seed(5557)
        a, p, v = torch.rand((3, 128), generator=g, dtype=torch.float64)
        scores = torch.randn((128, 2), generator=g, dtype=torch.float64)
        z, x = m.project(a, p, v, scores)
        refs = torch.stack((a, p, v))
        torch.testing.assert_close(x, z.maximum(refs.amin(0)).minimum(refs.amax(0)))
        old = m.m.OnsetTrust(torch.eye(2, dtype=a.dtype))(scores, a, p, v)[0]
        stats = m.diagnostics(z, x, old, a)
        self.assertTrue((stats[:, 4] <= stats[:, 3] + 1e-14).all())
        for r in ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.1, 0.3]):
            r = a.new_tensor(r).expand_as(scores)
            z, x = m.project(a, p, v, r)
            torch.testing.assert_close(z, x)
        with self.assertRaises(ValueError):
            m.project(a, p, v, scores * torch.nan)

    def test_wrong_direction(self):
        # Both endpoints higher than a, with a large negative fitted weight.
        a, p, v = torch.tensor([0.5, 0.9, 0.6], dtype=torch.float64).unbind()
        z, x = m.project(a, p, v, a.new_tensor([-1.0, 1.0]))
        self.assertLess(z, a)
        self.assertEqual(x, a)
        c = m.diagnostics(z, x, v, a)
        self.assertEqual(c[2], 0)
        self.assertEqual(c[-1], 1)
        with self.assertRaises(ArithmeticError):
            m.diagnostics(a - 0.2, a - 0.2, v, a)

    def test_original_recovery(self):
        g = torch.Generator().manual_seed(45)
        x = torch.randn((7, 3, 19, m.m.WIDTH), generator=g, dtype=torch.float64)
        x[5, ..., 59:] = 0
        beta = torch.randn((7, 2, m.m.WIDTH), generator=g, dtype=torch.float64)
        a = torch.rand((3, 19), generator=g, dtype=torch.float64)
        p, v = torch.rand((2, 19), generator=g, dtype=torch.float64)
        y, w, d = m.expand(x, beta, a, p, v)
        old, rates = m.m.predictions(x, beta, a, p, v)
        np.testing.assert_array_equal(old[:-2], np.stack(np.broadcast_arrays(*y[9:])))
        np.testing.assert_array_equal(rates, w)
        self.assertEqual(d.shape, (3, 19, len(m.METRICS)))
