"""Check causal single-slot faults, attention fractions and hindsight bounds."""

import unittest

import numpy as np
import rtm_trust_cause_slot_damage_score as score
import torch

trial = score.trial


class DamageChecks(unittest.TestCase):
    def test_replace_one(self):
        flags = np.ones((1, 5), bool)
        index = flags.cumsum(1) - 1
        z = np.random.default_rng(1789).normal(size=(3, 1, 5, 4, 2))
        pos, past = trial.data.collect(flags, z)
        x = torch.zeros((2, 5, 73), dtype=torch.float64)
        x[:, :, 8:64] = torch.from_numpy(past.reshape(1, 5, 56))
        a, b, c, d = trial.interventions(x, index, z, pos)
        torch.testing.assert_close(a, d)
        torch.testing.assert_close(a[:, :, 16:], b[:, :, 16:])
        torch.testing.assert_close(c[:, :, 16:], b[:, :, 16:])
        self.assertFalse(c[:, :, 8:16].any())
        np.testing.assert_array_equal(
            b[1, :, 8:16].numpy(), (z[1, 0, 1:4] - z[2, 0, 1:4]).reshape(3, 8)
        )

    def test_share_ignores_blank_slots(self):
        z = torch.zeros((5, 8, 8), dtype=torch.float64)
        mass = torch.tensor(
            [[[0.1, 0.2, 0.1, 0.2, 0.04, 0.05, 0.05, 0.07]]], dtype=z.dtype
        )
        count = torch.full((5,), 2)
        baseline = trial.difference(z, mass, count)
        self.assertFalse(baseline.any())
        z[:, :, 2:] = 10
        self.assertFalse(trial.difference(z, mass, count).any())
        z[:, :, 0] = 1
        self.assertTrue((trial.difference(z, mass, count) > 0).all())

    def test_selection_before_mixing(self):
        p = np.array([[[1.0], [0.0]], [[0.0], [1.0]], [[0.0], [1.0]]])
        gate = np.array([[[0.1], [-0.1]], [[0.0], [0.0]]])
        a = np.full((1, 256), 0.25)
        values = score.losses(p, gate, a, np.ones(1))
        self.assertAlmostEqual(values["correct"]["select"][0], 0.0)
        self.assertAlmostEqual(values["correct"]["rate"][0], 0.75)
        self.assertAlmostEqual(values["correct"]["oracle"][0], 0.0)
        self.assertAlmostEqual(values["damaged"]["rate"][0], 0.0)
        self.assertAlmostEqual(values["half"]["select"][0], 0.5 * 0.75**2)

    def test_extremes(self):
        rng = np.random.default_rng(1790)
        p = rng.random((3, 2, 31))
        a = rng.random((31, 256))
        y = rng.integers(2, size=31).astype(float)
        margin = rng.random((2, 2, 31)) - 0.5
        for name, row in score.losses(p, margin, a, y).items():
            for k in ("select", "use", "drop"):
                self.assertTrue((row["oracle"] <= row[k] + 1e-12).all(), name)
        with self.assertRaises(AssertionError):
            score.losses(p, margin, a, y + 0.5)
