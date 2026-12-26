"""Small cases with exact optima for the cell-specific memory policy."""

import importlib.util
import unittest

READY = all(
    importlib.util.find_spec(k) is not None
    for k in (
        "numpy",
        "torch",
        "scipy",
        "clarabel",
        "rtm_carry_online_budget_gate_cellfit",
    )
)
if READY:
    import numpy as np
    import rtm_carry_online_budget_gate_cellfit as model
    import torch


@unittest.skipUnless(READY, "Requires RTM evaluation dependencies")
class TestCellPolicy(unittest.TestCase):
    def test_box_and_guard(self):
        slack = np.array([2.0, 0.25])
        linear = np.array([[1.0, 1.0, -1.0], [0.0, 0.0, 0.0]])
        bend = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        main = np.array([True, False])
        t, dual, _ = model.solve(slack, linear, bend, main)
        np.testing.assert_allclose(t, [0.5, 0.5, 0.0], atol=1e-5)
        actual, bound, left = model.certificate(slack, linear, bend, main, t, dual)
        self.assertAlmostEqual(actual, 0.75, places=7)
        self.assertGreaterEqual(bound, 0.75 - 1e-12)
        self.assertLess(bound - actual, 1e-7)
        self.assertGreater(left, -1e-8)

    def test_two_cells_share_guard(self):
        args = (
            np.array([1.0, 0.5]),
            np.array([[1.0, 1.0], [-1.0, -1.0]]),
            np.array([[1.0, 1.0], [0.0, 0.0]]),
            np.array([True, False]),
        )
        t, dual, _ = model.solve(*args)
        np.testing.assert_allclose(t, [0.25, 0.25], atol=1e-6)
        actual, bound, _ = model.certificate(*args, t, dual)
        self.assertAlmostEqual(actual, 0.375, places=7)
        self.assertAlmostEqual(bound, 0.375, places=7)

    def test_mask_cell_index_and_implicit_retain(self):
        table = torch.zeros(24, 9, 5, dtype=torch.float64)
        table[..., 0] = 0.5
        t = np.zeros(216)
        t[17] = 0.25
        y = model.mix(table, t)
        self.assertEqual(y[1, 8].tolist(), [0.375, 0.0, 0.0, 0.0, 0.25])
        self.assertEqual(1 - y[1, 8].sum().item(), 0.375)
        self.assertEqual((table != y).sum().item(), 2)
