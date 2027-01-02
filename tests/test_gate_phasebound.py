"""An oracle with separate phase choices must respect the unit interval."""

import importlib.util
import unittest

READY = all(
    importlib.util.find_spec(k) is not None
    for k in (
        "numpy",
        "torch",
        "scipy",
        "clarabel",
        "rtm_carry_online_budget_gate_phasebound",
    )
)
if READY:
    import torch
    from rtm_carry_online_budget_gate_phasebound import maximize


@unittest.skipUnless(READY, "Requires RTM evaluation dependencies")
class TestPhaseBound(unittest.TestCase):
    def test_mixed_endpoints_and_vertex(self):
        x = torch.zeros(2, 3, dtype=torch.float64)
        t, best = maximize(
            x,
            x.new_tensor([[1.0, -1.0, 2.0], [0.0, 1.0, 3.0]]),
            x.new_tensor([[1.0, 1.0, 0.0], [0.0, 2.0, 1.0]]),
        )
        self.assertEqual(t.tolist(), [[0.5, 0.0, 1.0], [0.0, 0.25, 1.0]])
        self.assertEqual(best.tolist(), [2.25, 2.125])
