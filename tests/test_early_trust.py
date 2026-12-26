import unittest

import torch

from research.runtime.rtm_early_trust import EarlyTrust
from research.runtime.rtm_group_trust import indices
from research.runtime.rtm_split_trust import keys


class TestEarly(unittest.TestCase):
    def test_boundary(self):
        rng = torch.Generator().manual_seed(4)
        p, q = [torch.rand(n, generator=rng, dtype=torch.float64) for n in (576, 288)]
        model = EarlyTrust(p, q)
        x = torch.zeros((4, 43), dtype=p.dtype)
        x[:, 3] = 1
        x[:, 4] = torch.tensor([7, 8, 7, 8])
        x[:, 10] = torch.tensor([0.5, 0.5, 0.25, 0.25])
        fixed = x[:, 8] + 0.25
        z = torch.rand((3, 4), generator=rng, dtype=p.dtype)
        base = fixed + q[indices(x, fixed)] * (z - fixed)
        torch.testing.assert_close(base, model(x, fixed, z, coarse=True))
        expected = base.clone()
        expected[:, 0] = fixed[0] + p[keys(x, fixed, z)[:, 0]] * (z[:, 0] - fixed[0])
        torch.testing.assert_close(model(x, fixed, z), expected)
        torch.testing.assert_close(model(x, fixed, z.roll(1, 0)), expected.roll(1, 0))
        with self.assertRaises(ValueError):
            EarlyTrust(p, -q)
