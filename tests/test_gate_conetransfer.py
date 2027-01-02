"""Small independent checks for the conic training and evaluation boundary."""

import importlib.util
import unittest
from unittest.mock import patch

READY = all(
    importlib.util.find_spec(k) is not None
    for k in ("torch", "scipy", "clarabel", "rtm_carry_online_budget_gate_conetransfer")
)

if READY:
    import rtm_carry_online_budget_gate_conetransfer as study
    import torch


@unittest.skipUnless(
    READY, "Requires the RTM evaluation path, PyTorch, SciPy and Clarabel"
)
class TestConicTransfer(unittest.TestCase):
    def test_known_optimum_on_both_sides_of_the_target(self):
        # Only one state contributes. Its gain is (x - x^2) * 1e-6,
        # so the best possible value is 0.25e-6 at x = 1/2.
        state = torch.tensor([0])
        q = torch.zeros(1, 5, 9, dtype=torch.float64)
        q[:, :, 0] = 1
        b = q.new_zeros(1, 5)
        b[0, 0] = 1e-6
        c = torch.diag_embed(b)
        part = state, q, torch.tensor([[0, 0]]), b, c
        for bound, decision in [(0.2, "feasible"), (0.3, "infeasible")]:
            target = b.new_full((24,), -1e-6)
            target[0] = bound * 1e-6
            result = study.cone.certify([[part] * 4], target)
            expected = (0.25 - bound) * 1e-6
            self.assertEqual(result["decision"], decision)
            self.assertLessEqual(result["lower"], expected + 1e-14)
            self.assertGreaterEqual(result["upper"], expected - 1e-14)
            self.assertLess(result["upper"] - result["lower"], 1e-10)

    def test_held_read_outcome_and_target_do_not_reach_solver(self):
        common = torch.tensor(
            [
                [1, 0, 0, 0, 0, 0.1, 0, 0],
                [1, 0, 1, 0, 0, 0.1, 0, 0],
                [1, 0, 1, 1, 0, 0.1, 0, 0],
            ],
            dtype=torch.float64,
        )
        x = torch.cat((common, common.clone()))
        x[3:, 7] = 2
        state = torch.tensor([0, 4, 8])
        group = torch.tensor([[0, 0]])
        b = x.new_zeros(1, 6)
        b[0, 1] = 1e-6
        c = torch.diag_embed(b)
        original = (x, None, None, group, b, c)
        read = (state, x.new_ones(3, 5, 2))
        for hold in range(3):
            snapshots = []

            def record(groups, target, snapshots=snapshots):
                tensors = [target] + [part for g in groups for p in g for part in p]
                snapshots.append(tuple(study.basis.digest(t) for t in tensors))
                return {"point": [[20, 0.5]]}

            def check(change, hold=hold):
                panels = [original] * 12
                reads = [read] * 12
                targets = [x.new_zeros(24) for _ in range(3)]
                if change:
                    targets[hold].fill_(0.125)
                    for h in range(4 * hold, 4 * hold + 4):
                        panels[h] = (x, None, None, group, -b, c)
                        reads[h] = (state, read[1] * 100)
                return study.run(
                    hold, panels, targets, reads, 0, "direct", True, {}, {}
                )

            with patch.object(study.cone, "certify", side_effect=record):
                a = check(False)
                other = check(True)
            self.assertEqual(snapshots[0], snapshots[1])
            self.assertEqual(a["cuts"], other["cuts"])
            self.assertEqual(a["certificate"], other["certificate"])
            self.assertNotEqual(a["scores"], other["scores"])
            self.assertNotEqual(a["heldMargins"], other["heldMargins"])
