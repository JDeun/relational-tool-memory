"""Independent analytic examples for the R5188 fallback rule."""

import importlib.util
import math
import unittest

READY = all(
    importlib.util.find_spec(k) is not None
    for k in ("torch", "scipy", "clarabel", "rtm_carry_online_budget_gate_fallback")
)
if READY:
    import rtm_carry_online_budget_gate_fallback as policy
    import torch


@unittest.skipUnless(READY, "Requires RTM evaluation dependencies")
class TestFallback(unittest.TestCase):
    def ratio(self, values):
        return policy.boundary(
            *(torch.tensor(values(t), dtype=torch.float64) for t in (0.0, 0.5, 1.0))
        )

    def test_concave_and_linear_constraints(self):
        self.assertAlmostEqual(
            self.ratio(lambda t: [1 - t * t, 2 - t]), math.sqrt(0.5), places=13
        )
        self.assertAlmostEqual(
            self.ratio(lambda t: [1 - t * t, 2 - 3 * t]), 0.5, places=13
        )

    def test_keep_on_failed_training_and_replace_when_safe(self):
        self.assertEqual(self.ratio(lambda t: [-1 + 2 * t]), 0.0)
        self.assertEqual(self.ratio(lambda t: [t]), 0.0)
        self.assertEqual(self.ratio(lambda t: [1 - 0.4 * t]), 1.0)

    def test_implicit_retain_also_shrinks(self):
        x = torch.tensor([[0.25, 0.0, 0.0, 0.0, 0.25]], dtype=torch.float64)
        y = policy.mix(x, 0.5)
        self.assertEqual(y.tolist(), [[0.125, 0.0, 0.0, 0.0, 0.625]])
        self.assertEqual(1 - y.sum().item(), 0.25)
        self.assertEqual(x.sum().item(), 0.5)
