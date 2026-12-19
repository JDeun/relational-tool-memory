"""Check neutral inputs and scalar changes to conditional cause odds."""

import unittest

import numpy as np
import rtm_trust_cause_neutral_fit as study
import torch


class NeutralChecks(unittest.TestCase):
    def test_invariant_to_prior(self):
        g = torch.Generator().manual_seed(169001)
        x = torch.rand(16, 2, 8, dtype=torch.float64, generator=g)
        x[0, 1, 2:4] = 0
        x = x.div(2 * x.sum(-1, keepdim=True))
        a = study.neutral(x.flatten(1))
        x[:, 0] = x[:, 0].flip(1)
        b = study.neutral(x.flatten(1))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(a[0, :8], a[0, 8:]))
        torch.testing.assert_close(a[1:, 2:4].sum(-1), a[1:, 4:6].sum(-1))
        self.assertTrue(torch.equal(a, study.neutral(a)))

    def test_scalar_baselines(self):
        z = np.array(
            [
                [[0.1, 0.1], [0.2, 0.2], [0.05, 0.05], [0.2, 0.1]],
                [[0.1, 0.1], [0, 0], [0.1, 0.2], [0.4, 0.1]],
            ]
        )
        out = study.odds(z)
        p = out[:, 0, 1].sum(-1) / 0.5
        np.testing.assert_allclose(p, [16 / 17, 2 / 3, 0.5])
        for v in out:
            np.testing.assert_array_equal(v[1], z[1])
            np.testing.assert_array_equal(v[:, [0, 3]], z[:, [0, 3]])
