"""Check R3541 state labels against explicit hidden trajectories and delivery masks."""

from itertools import product

import numpy as np
import rtm_carry_online_budget_factor as factor
import rtm_carry_online_current_pool_regimes_checks as regimes
import torch


def fixture():
    rng = np.random.default_rng(354101)
    rows = []
    for _ in range(64):
        table, blank = rng.uniform(0.003, 0.07, (2, 3, 16))
        rows.append((torch.from_numpy(table), torch.from_numpy(blank), 1, None))
    hazards = np.zeros((63, 2))
    hazards[[3, 26, 40]] = [[0.25, 0.13], [0.11, 0.15], [0.3, 0.2]]
    return (
        np.array([0.2, 0.5, 0.3]),
        np.array([0.6, 0.1, 0.3]),
        rows,
        np.arange(0, 64, 8),
        hazards,
    ), [0, 1, 2, 0, 1, 0, 1, 2]


def enumerate_states(args, slots, pattern):
    first, rule, rows, steps, hazards = args
    priors = []
    paths = []
    for w, episode in regimes.episodes(hazards, 64):
        if w <= 0:
            continue
        for a, b in product(range(3), repeat=2):
            priors.append(w * first[a] * rule[b])
            paths.append(episode)
    mass = np.array(priors)
    np.testing.assert_allclose(mass.sum(), 1, atol=1e-14, rtol=0)
    path = np.stack(paths)
    a, b = np.tile(np.indices((3, 3)).reshape(2, -1), len(paths) // 9)
    out = []
    for t, (table, blank, point, _) in enumerate(rows):
        channel = np.ones(16)
        if t in steps:
            j = list(steps).index(t)
            choices = [point] + [k for k in factor.trial.trial.POINTS if k != point]
            bit = (pattern >> j) & 1
            channel = np.where(
                factor.trial.trial.REPLY[choices[slots[j]] - 1][bit] > 0.5, 0.95, 0.05
            )
        phase = path[:, t].copy()
        phase[(phase == 0) & (path[:, :t] > 0).any(1)] = 3
        obs = table.numpy()
        likelihood = obs[np.where(phase == 1, b, a)]
        fail = phase == 2
        likelihood[fail] = blank.numpy()[a[fail]] * obs[b[fail]].sum(-1, keepdims=True)
        terms = mass[:, None] * likelihood * channel
        hit = terms[:, 1::2].sum(-1)
        mass = terms.sum(-1)
        z = mass.sum()
        split = [v[phase == k].sum() / z for k in range(4) for v in (mass, hit)]
        out.append([np.log(z), hit.sum() / z, *split])
    return np.array(out).T


def verify():
    args, slots = fixture()
    raw = factor.tree(args, slots)
    steps = args[3]
    counts = 1 << np.searchsorted(steps, np.arange(64), side="right")
    offset = counts.cumsum() - counts
    error = 0.0
    for pattern in (0, 1, 37, 85, 170, 255):
        ref = enumerate_states(args, slots, pattern)
        error = max(error, abs(ref - raw[:, offset + pattern % counts]).max())
    assert error < 2e-12
    print("trajectory maximum", error)
    words = np.arange(9) * 23
    first = np.arange(18).reshape(2, 9) % 4
    bits = (np.arange(18)[None, :] >> np.arange(2)[:, None]) & 1
    post = factor.posterior(raw, steps, words, first, bits)
    error = 0.0
    for t in (40, 47, 48, 55, 56, 63):
        for s, i in product(range(2), range(9)):
            for second in (0, 1):
                j = 9 * s + i
                terms = []
                for mask, w in enumerate(factor.panel.WEIGHTS):
                    if (mask >> first[s, i]) & 1 != bits[0, j] or (
                        second and (mask >> 5) & 1 != bits[1, j]
                    ):
                        continue
                    row = raw[:, offset[t] + (words[i] ^ mask) % counts[t]]
                    mass = w * np.exp(row[0])
                    terms.append(np.r_[mass, mass * row[2:]])
                total = np.sum(terms, axis=0)
                ref = (total[1:] / total[0]).reshape(4, 2)
                error = max(error, abs(post[second, s, i, t] - ref).max())
    print("delivery maximum", error)
    assert error < 1e-12


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()
