"""R1867. Sum over all starts, ends and rule pairs without the tracker recurrence."""

import unittest

import numpy as np
import rtm_carry_probe_return as study
import torch


def explicit(args, bits, choices):
    first, prior, rows, steps, hazards = args
    normal, alt, failure = [], [], []
    for t, (obs, base, p, _) in enumerate(rows):
        f = np.ones(16)
        if t in steps:
            j = steps.index(t)
            slot = choices[j]
            point = ([p] + [i for i in (1, 2, 3) if i != p])[slot]
            f = np.where(((np.arange(16) >> point) & 1) == bits[j, slot], 0.95, 0.05)
        normal.append(obs.numpy() @ f)
        failure.append(base.numpy() @ f)
        alt.append(obs.numpy().sum(-1))
    normal, failure, alt = map(np.array, (normal, failure, alt))
    length = study.trial.factors.age.baseline(len(rows))[1]
    no_start = np.r_[1.0, np.cumprod(1.0 - hazards.sum(-1))]
    results = []
    for t in range(len(rows)):
        last = max((s for s in steps if s <= t), default=-1)
        z = no_start[t] * (first @ normal[: t + 1].prod(0))
        tagged = np.zeros(2)
        for start in range(1, t + 1):
            initial = no_start[start - 1] * hazards[start - 1]
            for stop in range(start + 1, t + 2):
                # stop is the first restored step. A right-censored spell may continue.
                d = stop - start
                mass = length[d - 1] if stop <= t else 1.0 - length[: d - 1].sum()
                old = first * normal[:start].prod(0) * normal[stop : t + 1].prod(0)
                change = old[:, None] * (prior * normal[start:stop].prod(0))
                fault = (old * failure[start:stop].prod(0))[:, None] * (
                    prior * alt[start:stop].prod(0)
                )
                joint = mass * initial * np.array([change.sum(), fault.sum()])
                z += joint.sum()
                if start <= last < stop <= t:
                    tagged += joint
        results.append(tagged / z)
    return np.stack(results)


class ReturnChecks(unittest.TestCase):
    def test_duration_and_rule_pairs(self):
        rng = np.random.default_rng(186701)
        n = 22
        first, prior = rng.dirichlet(np.ones(4), 2)
        rows = []
        for t in range(n):
            base = rng.dirichlet(np.ones(16), 4)
            obs = base.copy()
            p = t % 3 + 1
            obs[:, (np.arange(16) >> p) & 1 == 1] = 0
            rows.append((torch.from_numpy(obs), torch.from_numpy(base), p, 0))
        steps = [0, 1, 7, 9, 13, 14, 16, 19]
        bits = rng.integers(0, 2, (8, 3))
        for mask in ([1, 0], [0, 1], [1, 1]):
            args = (
                first,
                prior,
                rows,
                steps,
                rng.uniform(0.02, 0.10, (n - 1, 2)) * mask,
            )
            _, picks, q = study.replay(args, bits)
            expected = explicit(args, bits, picks)
            np.testing.assert_allclose(q, expected, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(q[steps], 0)
            np.testing.assert_array_equal(q.max(0) > 0, np.array(mask, dtype=bool))
