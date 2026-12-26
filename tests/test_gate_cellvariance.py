"""Analytic checks on centered action forecasts and constrained optimization."""

import importlib.util
import unittest

READY = all(
    importlib.util.find_spec(k) is not None
    for k in (
        "numpy",
        "torch",
        "scipy",
        "clarabel",
        "rtm_carry_online_budget_gate_cellvariance",
    )
)
if READY:
    import numpy as np
    import rtm_carry_online_budget_gate_cellvariance as study
    import torch
    from scipy import sparse


@unittest.skipUnless(READY, "Requires RTM evaluation dependencies")
class TestCellVariance(unittest.TestCase):
    def test_operators_agree_with_empty_states(self):
        rng = np.random.default_rng(5196)
        counts = rng.integers(0, 9, (12, 9))
        counts[7] = 0
        table = rng.dirichlet(np.ones(6), (24, 9))[..., 1:]
        actual = study.difference(counts) @ table.ravel()
        avg = study.avg.tables(torch.from_numpy(table), torch.tensor(counts))["average"]
        np.testing.assert_allclose(
            actual.reshape(table.shape), table - avg.numpy(), rtol=0, atol=1e-15
        )

    def test_fixed_cell_and_known_optimum(self):
        b = np.zeros((1, 2, 5))
        c = np.zeros((1, 2, 5, 5))
        b[0, 0, 0] = 1e-6
        c[0, 0, 0, 0] = 1e-6
        H = sparse.diags([1e-6] + [0.0] * 9, format="csc")
        x0 = np.zeros(10)
        x0[5] = 0.75
        active = np.array([True, False])
        setup = study.setup(b, c, np.array([0.1e-6]), active)
        for k, opt in ((1.0, 0.5), (2.0, 0.25)):
            z, dual, _ = study.optimize(setup, active, k * H, b.ravel(), x0)
            self.assertAlmostEqual(z[0], opt, places=5)
            self.assertTrue((z[5:] == x0[5:]).all())
            self.assertTrue((dual >= 0).all())
            self.assertLessEqual(z[:5].sum(), 1.0 + 1e-12)
