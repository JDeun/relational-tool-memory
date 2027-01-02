import unittest

import numpy as np
import rtm_carry_online_budget_observable_limit as bound
import torch

from research.runtime.rtm_change_trust import ChangeTrust
from research.runtime.rtm_split_trust import SplitTrust, accumulate, keys


class TrustTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(5)
        x = torch.rand((53, 43), generator=g, dtype=torch.float64)
        x[:, 1:4] = torch.eye(3)[torch.arange(53) % 3].double()
        x[:, 4] = torch.arange(53)
        x[:, 5] = torch.arange(53) % 2
        self.x = x
        self.fixed = x[:, 11].clone()
        self.z = x[:, 12:15].T.clone()
        self.w = x[:, 16:19].T.clone()
        self.y = x[:, 20].clone()

    def test_compatible(self):
        x, f, z = self.x, self.fixed, self.z
        np.testing.assert_array_equal(
            keys(x, f, z), bound.index(x.numpy(), f.numpy(), z.numpy())
        )
        stats = accumulate(x, f, z, self.y, self.w)
        layer = SplitTrust(stats)
        ref = ChangeTrust(stats.reshape(2, 72, 8).sum(-1))
        torch.testing.assert_close(layer.parent, ref.rates)
        y = layer(x, f, z)
        torch.testing.assert_close(y.roll(1, 0), layer(x, f, z.roll(1, 0)))
        self.assertTrue(
            (
                (y >= torch.minimum(z, f) - 1e-14) & (y <= torch.maximum(z, f) + 1e-14)
            ).all()
        )
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(stats[0].sum(), (self.w * (z - f) ** 2).sum())
        torch.testing.assert_close(
            stats[1].sum(), (self.w * (z - f) * (self.y - f)).sum()
        )

    def test_empty_and_invalid(self):
        x, f, z = self.x, self.fixed, self.z
        layer = SplitTrust(torch.zeros(2, 576, dtype=torch.float64))
        torch.testing.assert_close(layer(x, f, z), f.expand_as(z))
        with self.assertRaises(ValueError):
            accumulate(x, f, z, self.y, -self.w)
        x[0, 4] = float("nan")
        with self.assertRaises(ValueError):
            layer(x, f, z)
