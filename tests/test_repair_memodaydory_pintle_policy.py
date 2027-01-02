"""Hand checks for PINTLE decisions, fragment accounting and tool holdouts."""

import unittest

try:
    import numpy as np
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_pintle_policy as policy


@unittest.skipIf(torch is None, "requires torch")
class PintlePolicy(unittest.TestCase):
    def test_commands_before_final_edits(self):
        # Each row runs under both the ordinary and the conditional policy.
        values = torch.tensor(
            [
                [1.0, 1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0, -1.0],
                [-1.0, -1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0, -1.0],
            ]
        )
        roles = torch.tensor([0, 1] * 5)
        expected = [1, -1, -1, 1, -1, -1, 1, 1, -1, -1]
        self.assertEqual(policy.direct(values, roles).tolist(), expected)
        self.assertEqual(policy.direct(values, roles, hard=True).tolist(), expected)

    def test_continuous_and_strict_sign(self):
        z = torch.tensor([[0.5, 0.5, -0.25, 0.75], [0.0, 0.0, -1.0, 1.0]])
        roles = torch.tensor([0, 1, 0, 1])
        self.assertEqual(policy.direct(z, roles).tolist(), [0.5, 0.125, 0, 0])
        self.assertEqual(policy.direct(z, roles, hard=True).tolist(), [1, -1, -1, -1])

    def test_skip_only_strong_overrides_and_irrelevant_policy(self):
        z = torch.tensor(
            [
                [1.0, 1.0, 0.5, 0.9],
                [1.0, 1.0, -0.8, -0.5],
                [1.0, 1.0, 0.9, 0.49],
                [1.0, 1.0, -0.5, 0.5],
            ]
        )
        mask = torch.ones((4, 3), dtype=torch.bool)
        mask[-1] = torch.tensor([False, True, False])
        roles = torch.tensor([0, 1] * 4)
        requested = policy.requested(z, roles, mask)
        self.assertEqual(
            requested.int().tolist(),
            [
                [0, 0, 1],
                [0, 0, 1],
                [0, 0, 1],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 0, 0],
                [0, 1, 0],
            ],
        )

    def test_recheck_counts_and_joint_correction(self):
        # One copied error, one repair, one loss for the weak verb reads.
        # The last row repeats the repair and must not break the tie.
        low = torch.tensor(
            [
                [-0.1, -0.6, 0.9, -0.2],
                [-0.2, 0.7, 0.9, -0.3],
                [0.3, 0.8, 0.9, 0.1],
                [-0.2, 0.7, 0.9, -0.3],
            ]
        )
        deep = torch.tensor(
            [
                [-0.3, -0.9, 0.8, 0.4],
                [0.1, 0.9, 0.8, 0.3],
                [-0.1, 0.7, -0.8, 0.6],
                [0.1, 0.9, 0.8, 0.3],
            ]
        )
        ids = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [3, 4, 5]])
        counts, gates = policy.reliability(low, deep, torch.ones_like(low), ids)
        self.assertEqual(counts[0, 0].tolist(), [0, 1, 1, 1])
        self.assertEqual(counts[1, 1].tolist(), [2, 0, 0, 1])
        self.assertEqual(counts[2, 0].tolist(), [0, 1, 2, 0])
        self.assertEqual(counts.sum().item(), 9)
        self.assertEqual(gates.int().tolist(), [[0, 0], [0, 0], [1, 0]])
        out, picks = policy.choose(low, deep, gates)
        self.assertEqual(picks.int().tolist(), [[0, 0, 1]] * 4)
        torch.testing.assert_close(out, torch.cat([low[:, :2], deep[:, 2:]], dim=1))

    def test_cross_tool_fragment_overlap_is_rejected(self):
        features = torch.ones((4, 24, 2), dtype=torch.float64)
        ids = np.arange(24).reshape(8, 3)
        labels = torch.ones((8, 4), dtype=torch.float64)
        tools = np.arange(8)
        ids[7, 2] = ids[0, 2]
        with self.assertRaisesRegex(ValueError, "Shared fragment"):
            policy.fit_parts(features, ids, labels, tools)
        with self.assertRaisesRegex(ValueError, "eight training tools"):
            policy.fit_parts(features, ids, labels, tools + 1)
