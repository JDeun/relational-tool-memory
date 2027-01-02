"""R1635. Cross-check the factored recurrence against explicit rule pairs."""

import unittest

import numpy as np
import rtm_carry_rollout as trial
import torch


def enumerated(first, prior, rows, steps, answers, hazards, choices, error):
    n = len(rows)
    fixed = np.zeros_like(first)
    waiting = first.copy()
    live = np.zeros((2, n, len(first), len(first)))
    end = trial.factors.age.hazard(trial.factors.age.baseline(n)[1])
    result = []
    for t, (table, blank, point, _) in enumerate(rows):
        obs, base = table.numpy(), blank.numpy()
        factor = np.ones(16)
        if t in steps:
            j = steps.index(t)
            order = [point] + [p for p in trial.trial.POINTS if p != point]
            p = order[choices[j]]
            answer = answers[j, choices[j]]
            factor = np.where(((np.arange(16) >> p) & 1) == answer, 1 - error, error)
        normal = obs * factor
        fault = base * factor
        current = live[:, :t]
        # For a fault the survey follows B and execution follows A.
        joint = np.stack(
            (
                (fixed + waiting) @ normal,
                current[0].sum((0, 1)) @ normal,
                (current[1].sum(0) @ obs.sum(1)) @ fault,
            )
        )
        z = joint.sum()
        result.append(joint.reshape(3, 8, 2).sum(1) / z)
        current[0] *= normal.sum(-1)[None, None, :] / z
        current[1] *= fault.sum(-1)[None, :, None] * obs.sum(-1)[None, None, :] / z
        fixed *= normal.sum(-1) / z
        waiting *= normal.sum(-1) / z
        move = end[:t][::-1, None, None]
        fixed += (current * move).sum((0, 1, 3))
        current *= 1 - move
        if t < n - 1:
            live[:, t] = (
                hazards[t, :, None, None]
                * waiting[None, :, None]
                * prior[None, None, :]
            )
            waiting *= 1 - hazards[t].sum()
    return np.stack(result)


class RolloutChecks(unittest.TestCase):
    def test_explicit_pairs(self):
        rng = np.random.default_rng(163501)
        first, prior = rng.dirichlet(np.ones(4), 2)
        n = 16
        rows = []
        steps = list(range(1, n, 2))
        answers = rng.integers(0, 2, (8, 3))
        for t in range(n):
            base = rng.dirichlet(np.ones(16), 4)
            obs = base.copy()
            p = 1 + t % 3
            obs[:, (np.arange(16) >> p) & 1 == 1] = 0
            rows.append((torch.from_numpy(obs), torch.from_numpy(base), p, 0))
        hazard = rng.uniform(0.01, 0.06, (n - 1, 2))
        args = (first, prior, rows, steps, hazard)
        for mode in trial.MODES:
            result = trial.run(args, answers, mode, 0.05)
            trial.audit(args, answers, result, mode, 0.05)
            expected = enumerated(
                first, prior, rows, steps, answers, hazard, result[2], 0.05
            )
            np.testing.assert_allclose(expected, result[1], atol=1e-12, rtol=0)

    def test_tied_choices(self):
        mass = np.ones((3, 16)) / 48
        for name in trial.MODES[2:]:
            self.assertEqual(trial.pick(name, 0, mass, [2, 3, 1], trial.trial.REPLY), 0)
        with self.assertRaises(AssertionError):
            trial.pick("same", 0, mass, [0, 2, 1], trial.trial.REPLY)
