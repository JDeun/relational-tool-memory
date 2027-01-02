"""Known scalar optima and the value of separately weighting two phases."""

import importlib.util
import unittest

READY = all(
    importlib.util.find_spec(k) is not None
    for k in (
        "numpy",
        "torch",
        "scipy",
        "clarabel",
        "rtm_carry_online_budget_gate_cellslope",
    )
)
if READY:
    import rtm_carry_online_budget_gate_cellslope as study
    import torch


@unittest.skipUnless(READY, "Requires RTM evaluation dependencies")
class TestCellSlope(unittest.TestCase):
    def test_slope_zero_interior_and_end(self):
        d = torch.tensor([-1.0, 0.0, 1.0, 5.0, 1.0], dtype=torch.float64)
        v = d.new_tensor([1.0, 0.0, 2.0, 1.0, 0.0])
        t, g = study.best(d, v)
        self.assertEqual(t.tolist(), [0.0, 0.0, 0.25, 1.0, 1.0])
        self.assertEqual(g.tolist(), [0.0, 0.0, 0.125, 4.0, 1.0])

    def test_opposing_directions(self):
        d = torch.tensor([1.0, -1.0], dtype=torch.float64)
        v = torch.ones_like(d)
        self.assertEqual(study.best(d.sum(), v.sum())[1].item(), 0.0)
        self.assertEqual(study.best(d, v)[1].sum().item(), 0.25)
