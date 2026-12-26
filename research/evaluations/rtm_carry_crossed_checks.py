"""R1643. Check policy selection, chronology and effect signs."""

import unittest

import numpy as np
import rtm_carry_crossed_score as score
import torch
from rtm_carry_rollout_checks import enumerated

trial = score.trial


class CrossedChecks(unittest.TestCase):
    def test_rank(self):
        a = np.array([0.95, 0.51, 0.06])
        b = np.array([0, 0.51, 1.0])
        self.assertEqual([trial.choose(k, a, b) for k in trial.RULES], [0, 2, 1, 2, 2])
        for k in trial.RULES:
            self.assertEqual(trial.choose(k, np.ones(3), np.ones(3)), 0)

    def test_contributions(self):
        out = score.split(np.array([[10.0, 4.0], [8.0, 1.0]]))
        self.assertEqual(out["forecast"], 6.5)
        self.assertEqual(out["selection"], 2.5)
        self.assertEqual(out["interaction"], -1.0)

    def test_policy(self):
        rng = np.random.default_rng(164301)
        first, prior = rng.dirichlet(np.ones(4), 2)
        steps = list(range(1, 16, 2))
        bits = rng.integers(0, 2, (8, 3))
        rows = []
        for t in range(16):
            base = rng.dirichlet(np.ones(16), 4)
            obs = base.copy()
            p = 1 + t % 3
            obs[:, (np.arange(16) >> p) & 1 == 1] = 0
            rows.append((torch.from_numpy(obs), torch.from_numpy(base), p, 0))
        hazard = rng.uniform(0.01, 0.06, (15, 2))
        args = (first, prior, rows, steps, hazard)
        for k in trial.RULES:
            result = trial.run(args, bits, k)
            trial.audit(args, bits, k, result)
            (blank, stored), choices, _ = result
            path = enumerated(first, prior, rows, steps, bits, hazard, choices, 0.05)
            np.testing.assert_allclose(stored, path[..., 1].sum(-1), atol=1e-12, rtol=0)
            for t in range(16):
                now = [t] if t in steps else []
                j = steps.index(t) if now else 0
                expected = enumerated(
                    first, prior, rows, now, bits[j:], hazard, choices[j:], 0.05
                )
                self.assertAlmostEqual(blank[t], expected[t, :, 1].sum(), places=12)
