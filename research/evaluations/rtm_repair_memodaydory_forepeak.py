"""FOREPEAK. An independent historical fit and shared reference instrument."""

import json

import torch
from rtm_repair_memodaydory_trunnion import LEVELS, f, g

SEEDS = range(1601301, 1601305)
GRID = torch.tensor(LEVELS, dtype=g.DT) / 8
BUDGETS = (0, 1, 4, 16, 64)


def estimate(calibrations):
    m = calibrations.shape[1]
    k = calibrations.sum(-1, keepdim=True)
    rate = 0.125 + 0.75 * GRID
    ll = k * rate.log() + (m - k) * (1 - rate).log()
    return (ll.softmax(1) * GRID).sum(-1)


def generate(seed, n):
    rng = torch.Generator().manual_seed(seed * 100 + 67)
    h = GRID[torch.randint(0, len(GRID), (n,), generator=rng)]
    u = torch.rand(n, 64, 2, generator=rng, dtype=g.DT)
    signal = (u[:, :, 0] < h[:, None]) ^ (u[:, :, 1] < 0.125)
    return h, signal


def policy(w, h, k):
    p = h[:, None, None]
    mass = (1 - p) * f._forecast(w, k) + p * f._forecast(w, k, True)
    norm = mass.sum(2)
    payoff = (norm[:, :, None] + 3 * mass - mass.flip(-1)) / 4 if k == "joint" else mass
    answers = f._best(payoff / norm[:, :, None])
    value = f._select(payoff, answers)
    actions = torch.empty(len(w), 5, dtype=torch.long)
    for lo, hi, end in [(1, 5, 21), (0, 1, 5)]:
        cost = f.COST * norm[:, lo:hi, None]
        take = value[:, hi:end].reshape(len(w), hi - lo, 2, 2).sum(-1) - cost
        options = torch.cat([value[:, lo:hi, None], take], 2)
        best = f._best(options / norm[:, lo:hi, None])
        actions[:, lo:hi] = best
        value[:, lo:hi] = f._select(options, best)
    return f.Policy(answers, actions)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({i: g.train(i) for i in SEEDS}, sort_keys=True, allow_nan=False))
