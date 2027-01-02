"""R1073–75. Marginal invariants, F removal and the direction of the reliability update."""

import unittest

import numpy as np
import rtm_age_dependence_direct as study
import torch


class DependenceTests(unittest.TestCase):
    def test_margins(self):
        rng = np.random.default_rng(107301)
        z = rng.dirichlet(np.ones(8), size=64).reshape(64, 2, 2, 2)
        x = study.data.encode(z)
        off = study.hide_fault(x).reshape(64, 16)
        for v in (x, off):
            np.testing.assert_array_equal(v[0, :8], v[0, 8:])
            m = study.fit.masses(torch.tensor(v)).numpy()
            np.testing.assert_allclose(m[:, :2], z[..., 1].sum(-1), atol=1e-12, rtol=0)
            np.testing.assert_allclose(m[:, 2:], z.sum((2, 3)), atol=1e-12, rtol=0)
        self.assertGreater(abs(off - x).max(), 0.01)
        np.testing.assert_array_equal(off[:, 8:10], off[:, 14:16])
        np.testing.assert_array_equal(off[:, 10:12], off[:, 12:14])

    def test_odds(self):
        z = np.zeros((64, 2, 2, 2))
        z[:, 0, 0, 0] = 0.75
        z[:, 1, 1, 1] = 0.25
        x = study.data.encode(z)
        m = study.fit.masses(torch.tensor(x))
        for s, want in ((0, 0.25), (np.log(3) / 16, 0.5), (-np.log(3) / 16, 0.1)):
            out = study.fit.combine(m, torch.full((64,), s, dtype=torch.float64))
            np.testing.assert_allclose(out, want, rtol=0, atol=1e-12)
