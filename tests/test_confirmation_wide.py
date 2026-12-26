import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_wide as m
import torch


class WideTest(unittest.TestCase):
    def test_prior_only(self):
        data = np.zeros((4, 4, 54, 55))
        old = np.zeros((4, 162, 163))
        rng = np.random.default_rng(5517)
        for i in range(4):
            x = torch.from_numpy(rng.normal(size=(3, 38, 162)))
            q = rng.uniform(size=(3, 38))
            w = rng.uniform(size=(2, 3, 38))
            y = rng.integers(0, 2, 38)
            m.base.add(old[i], x, q, w, y)
            m.base.add(data[i, 0], x[..., -54:].contiguous(), q, w, y)
        for i in range(4):
            ref = m.base.solve(old, i)[:, 2]
            self.assertFalse(ref[:-54].any())
            np.testing.assert_allclose(
                m.solve(data, i)[0], ref[-54:], atol=1e-12, rtol=0
            )

    def test_holdout(self):
        x = np.zeros((4, 4, 54, 55))
        x[2] = np.nan
        self.assertFalse(m.solve(x, 2).any())
        with self.assertRaises(ValueError):
            m.solve(x, 3)

    def test_layout(self):
        for i in range(8):
            self.assertIn(str(5509 + i), m.hidden.path(i).name)
        with self.assertRaises(ValueError):
            m.hidden.path(8)
