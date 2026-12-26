"""Synthetic regressions for R903–908. No checkpoints, network or test labels."""

import unittest

import numpy as np
import rtm_pair_gap_limit as limit
import rtm_pair_gap_phases as phases
import torch

score = phases.score


class ExperienceDiscount(unittest.TestCase):
    def test_boundary_gradient(self):
        x = torch.tensor([-0.1, 0.0, 0.4, 1.0, 1.1], requires_grad=True)
        g = score.fit.project(x)
        g.sum().backward()
        torch.testing.assert_close(g, torch.tensor([0.0, 0.0, 0.4, 1.0, 1.0]))
        torch.testing.assert_close(x.grad, torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]))

    def test_prefix_and_boundary(self):
        x = np.random.default_rng(19).dirichlet(np.ones(8), (2, 64)) / 2
        states = np.concatenate([np.zeros_like(x), x], -1)
        rows = score.gap.adjacent(states)
        np.testing.assert_array_equal(rows[:, 0, :8], x[:, 0])
        np.testing.assert_array_equal(rows[:, 1:, :8], x[:, :-1])
        states[:, 8:] = states[::-1, 8:].copy()
        np.testing.assert_array_equal(score.gap.adjacent(states)[:, :8], rows[:, :8])

    def test_neutral_keeps_both_forecasts(self):
        x = np.random.default_rng(23).dirichlet(np.ones(8), (2, 8)) / 2
        rows = score.gap.adjacent(np.concatenate([x, x], -1))
        neutral = phases.notice.neutral(rows)
        decode = phases.trial.choice.decode
        for a, b in zip(decode(rows)[1:3], decode(neutral)[1:3], strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(
            neutral.astype("f"), phases.notice.neutral(neutral).astype("f")
        )

    def test_no_record_leak_and_no_write(self):
        matches = np.arange(128) % 2 == 0
        off = np.full((128, 8), 0.3)
        verified = np.where(matches[:, None], 0.7, off)
        for w in (0.0, 0.25, 1.0):
            pred, g = score.apply_gate(verified, off, matches, np.full_like(off, w))
            np.testing.assert_array_equal(pred[~matches], off[~matches])
            self.assertFalse(g[~matches].any())
            np.testing.assert_allclose(pred[matches], 0.7 - w * 0.4)

    def test_ties_and_verified_exclusion(self):
        g = np.array([[0.0, 0.5, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0]])
        off = np.ones_like(g)
        base = off.copy()
        base[0] = 0.0
        y = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        row = limit.bound(g, off, base, np.array([True, False]), y, 0.25)
        self.assertEqual(row["active"], 3)
        self.assertAlmostEqual(row["calibrated"], (1 + 2 / 3) / 8)
        self.assertAlmostEqual(row["gainUpper"], 1 / 24)

    def test_recovery_clock_separate_per_environment(self):
        phase = np.array([[1] * 5 + [3] * 5, [0] * 3 + [2] * 4 + [4] * 3])
        masks = phases.phase_masks(phase)
        np.testing.assert_array_equal(
            masks["returnedRuleFirst4"][0].nonzero()[0], [5, 6, 7, 8]
        )
        self.assertEqual(masks["returnedInspectionFirst4"].sum(), 3)
        self.assertEqual(masks["inspectionFaultFirst4"].sum(), 4)
        self.assertTrue((sum(masks[k] for k in phases.NAMES) == 1).all())
