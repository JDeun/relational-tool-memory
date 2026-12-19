"""R2300–2305. Head assignments, normalization and agreement conditioning."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_family_score as run
import torch


class Family(unittest.TestCase):
    def test_heads(self):
        z = torch.arange(32).reshape(2, 8, 2)
        self.assertTrue(torch.equal(run.port.expand(z, 8), z))
        y = run.port.expand(z, 16)
        for j in (0, 1):
            self.assertTrue(torch.equal(y[:, j::2], z))
        with self.assertRaises(AssertionError):
            run.port.expand(z, 12)

    def test_precise_normalization(self):
        m = torch.nn.RMSNorm(4, eps=1e-5).double().requires_grad_(False)
        m.weight.copy_(torch.arange(4))
        x = torch.arange(12, dtype=torch.double).reshape(3, 4)
        torch.testing.assert_close(run.port.Norm(m)(x), m(x), atol=1e-14, rtol=0)

    def test_active_union(self):
        off = np.zeros((4, len(run.old.dev.W)), int)
        a, b = off.copy(), off.copy()
        self.assertIsNone(run.agreement(a, b, off)["conditional"])
        a[:2] = 1
        b[1:3] = 1
        z = run.agreement(a, b, off)
        self.assertAlmostEqual(z["overall"], 0.5)
        self.assertAlmostEqual(z["union"], 0.75)
        self.assertAlmostEqual(z["conditional"], 1 / 3)
        self.assertEqual(z["histories"], 3)
