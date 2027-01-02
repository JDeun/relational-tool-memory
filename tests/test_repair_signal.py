import unittest

import numpy as np
import rtm_carry_online_budget_repair_signal as run
import torch


class TestSignal(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(5300)
        x = torch.rand(32, 2, 8, dtype=torch.float64, generator=g) * 0.3
        z = torch.randn(32, 2, dtype=torch.float64, generator=g)
        self.model = run.trust.BindingTrust(x, z)
        self.x = torch.stack([x, x, x])
        self.z = torch.stack([z, z * 0.5, z * -0.25])

    def test_mean_no_signal_dependence(self):
        a = run.intervene(self.model, self.x, self.z, False)
        b = run.intervene(self.model, self.x, 100 * self.z, False)
        torch.testing.assert_close(a, b)
        constant = self.model.ymu[2:].atanh().expand_as(self.z)
        torch.testing.assert_close(a, self.model(self.x, constant))

    def test_symmetric_removes_order(self):
        a = run.intervene(self.model, self.x, self.z, True)
        b = run.intervene(self.model, self.x, self.z.roll(1, 0), True)
        torch.testing.assert_close(a, b)
        expected = self.z.tanh().mean(0).atanh().expand_as(self.z)
        torch.testing.assert_close(a, self.model(self.x, expected))

    def test_swaps_are_diagnostic(self):
        x = np.zeros((9, 16, 3))
        x[0] = 1
        x[7:] = 2
        rows = {str(k): x.copy() for k in range(4)}
        self.assertTrue(run.compare(rows)["pass"])
        rows["0"][6] = 1
        self.assertFalse(run.compare(rows)["pass"])
