"""R2699. Compare the online filter with independent enumeration of whole episodes."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_current_pool_regimes as run
import torch


def episodes(hazards, n):
    # Sample the entire history first, then hide its future observations.
    age = run.trial.factors.age
    duration = age.baseline(n)[1]
    survival = 1.0
    for start in range(1, n):
        rates = hazards[start - 1]
        for kind, prob in enumerate(rates, 1):
            possible = np.r_[
                duration[: n - start - 1], 1 - duration[: n - start - 1].sum()
            ]
            for length, q in enumerate(possible, 1):
                if prob * q > 0:
                    phase = np.zeros(n, int)
                    phase[start : start + length] = kind
                    yield survival * prob * q, phase
        survival *= 1 - rates.sum()
    yield survival, np.zeros(n, int)


def fixture(seed=269901):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(10):
        a, b = rng.uniform(0.001, 0.07, (2, 3, 16))
        rows.append((torch.from_numpy(a), torch.from_numpy(b), 1, None))
    hazards = rng.uniform(0.05, 0.25, (9, 2))
    return (
        np.array([0.2, 0.3, 0.5]),
        np.array([0.5, 0.1, 0.4]),
        rows,
        np.array([0, 2, 4, 7]),
        hazards,
    ), [0, 1, 2, 0]


def enumerate_prefixes(args, slots, pattern):
    first, rule, rows, steps, hazards = args
    n = len(rows)
    prior = []
    regimes = []
    original = []
    temporary = []
    for w, path in episodes(hazards, n):
        for a, b in product(range(3), repeat=2):
            prior.append(w * first[a] * rule[b])
            regimes.append(path)
            original.append(a)
            temporary.append(b)
    path = np.array(regimes)
    a, b = np.array(original), np.array(temporary)
    mass = np.array(prior)
    np.testing.assert_allclose(mass.sum(), 1.0, atol=1e-14, rtol=0)
    checks = {t: (i, k) for i, (t, k) in enumerate(zip(steps, slots, strict=True))}
    rows_out = []
    for t, (table, blank, point, _) in enumerate(rows):
        mask = np.ones(16)
        if t in checks:
            i, k = checks[t]
            order = [point] + [j for j in run.trial.trial.POINTS if j != point]
            bit = (pattern >> i) & 1
            reply = run.trial.trial.REPLY[order[k] - 1][bit]
            mask = np.where(reply > 0.5, 0.95, 0.05)
        change = path[:, t] == 1
        fault = path[:, t] == 2
        obs = table.numpy()
        normal = obs[np.where(change, b, a)]
        # Inspector faults affect the evidence but keep the original target rule.
        likelihood = (
            np.where(fault[:, None], blank.numpy()[a] * obs[b].sum(1)[:, None], normal)
            * mask
        )
        hit = mass * likelihood[:, 1::2].sum(-1)
        mass = mass * likelihood.sum(-1)
        z = np.array([((path[:, r] == 1) ^ change) & (r <= t) for r in steps])
        total = mass.sum()
        rows_out.append(
            np.r_[np.log(total), hit.sum() / total, z @ mass / total, z @ hit / total]
        )
    return np.stack(rows_out, axis=1)


class Regime(unittest.TestCase):
    def test_full_path_marginal(self):
        args, slots = fixture()
        data = run.tree(args, slots)
        steps = args[3]
        n = 2 ** np.searchsorted(steps, np.arange(len(args[2])), side="right")
        for pattern in range(16):
            reference = enumerate_prefixes(args, slots, pattern)
            np.testing.assert_allclose(
                data[:, n.cumsum() - n + pattern % n], reference, atol=2e-13, rtol=0
            )

    def test_fault_only(self):
        args, slots = fixture()
        args[4][:, 0] = 0.0
        data = run.tree(args, slots)
        self.assertFalse(data[2:].any())

    def test_same_time(self):
        args, slots = fixture()
        data = run.tree(args, slots)
        n = 2 ** np.searchsorted(args[3], np.arange(len(args[2])), side="right")
        for j, t in enumerate(args[3]):
            stop = n[: t + 1].sum()
            self.assertFalse(data[[2 + j, 6 + j], stop - n[t] : stop].any())


if __name__ == "__main__":
    unittest.main()
