"""Learned relevance, split integrity and mutation checks on synthetic inputs."""

import unittest

import numpy as np
import rtm_repair_routing_audit as audit
import rtm_repair_routing_conflict as conflict
import rtm_repair_routing_focus as focus
import rtm_repair_routing_probe as probe
import rtm_repair_routing_run as run
import torch

policy = audit.policy


class TestRouting(unittest.TestCase):
    def test_dual_coefficients_match_primal_ridge(self):
        rng = np.random.default_rng(6462)
        x = rng.normal(size=(20, 6))
        y = rng.normal(size=20)
        padded = np.column_stack([x, np.ones(len(x))])
        diag = np.diag([probe.RIDGE] * 6 + [0])
        expected = np.linalg.solve(padded.T @ padded + diag, padded.T @ y)
        np.testing.assert_allclose(probe.fit(x, y), expected, atol=1e-12, rtol=0)

    def test_probe_does_not_use_other_rows_or_sibling_labels(self):
        rng = np.random.default_rng(6463)
        v = {k: rng.normal(size=(312, 8)) for k in probe.FIELDS}
        design = probe.design(v, False)
        for a in v.values():
            a[96:144] += 1e3
            a[240:] += 1e3
            a[0] += 2
        np.testing.assert_array_equal(design[1:], probe.design(v, False)[1:])
        self.assertAlmostEqual(np.linalg.norm(design[0]), 1)
        group = np.repeat(np.arange(6), 8)
        label = np.tile([1.0, -1.0], 24)
        held = probe.crossfit(design, label, group)
        np.testing.assert_allclose(
            audit.isolated(design, label, group, held), 0, atol=1e-12, rtol=0
        )

    def test_order_reversal_is_antisymmetric(self):
        rng = np.random.default_rng(6464)
        x = {k: rng.normal(size=(384, 6)) for k in probe.FIELDS}
        swap = {
            k: v.reshape(96, 2, 2, 6)[:, ::-1].reshape(384, 6) for k, v in x.items()
        }
        np.testing.assert_allclose(probe.design(x, True), -probe.design(swap, True))

    def test_ablation_changes_last_two_coordinates_only(self):
        x = torch.arange(36).double().reshape(3, 2, 6)
        routed = run.route(x, np.array([10.0, 0.0, -2.0]))
        torch.testing.assert_close(
            routed[..., 4],
            torch.tensor([[3.0, 3.0], [0.0, 0.0], [-2.0, -2.0]], dtype=x.dtype),
        )
        torch.testing.assert_close(routed[..., 5], torch.tanh(2 * routed[..., 4]))
        blank = run.route(x, None)
        self.assertFalse(blank[..., 4:].any())
        torch.testing.assert_close(routed[..., :4], blank[..., :4])
        self.assertTrue(x[..., 4:].any())

    def test_comparison_includes_hard_blend_and_prior_fixed(self):
        x = np.array([0.0, -2.0, 3.0])
        prob = policy.probabilities(x, np.zeros_like(x))
        np.testing.assert_array_equal(prob[:2], [[0.5, 0, 1], [0.5, 0, 1]])
        np.testing.assert_allclose(prob[-1], [0.5, 0.25, 0.75])
        self.assertEqual(tuple(policy.HEADS[policy.EXT])[-6:], policy.GATES)
        self.assertEqual(len(policy.HEADS[policy.MATCH]), 8)
        self.assertEqual(policy.HEADS[policy.BLANK], "blank")

    def test_calibration_orientation_and_ties(self):
        p = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]])
        stats = focus.calibration(p, np.array([0, 1, 1]))
        np.testing.assert_array_equal(stats["hits"], [2.5, 0.5])
        np.testing.assert_array_equal(stats["highWrong"], [0, 2])
        np.testing.assert_allclose(stats["brier"], [0.25 / 3, 2.25 / 3])

    def test_better_than_blank_is_mandatory(self):
        split = np.full((2, 2, 43, 2, 2), 0.7)
        split[:, :, 0, :] = [0.705, 0.701]
        rate = split.mean(-1)
        self.assertTrue(conflict.improvement(rate, split)["improve"])
        rate[1, 0, -1, 0] = rate[1, 0, 0, 0]
        self.assertFalse(conflict.improvement(rate, split)["improve"])
