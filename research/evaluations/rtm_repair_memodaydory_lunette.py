"""LUNETTE. Fit a query-specific trust gate on a separate calibration split."""

import json
from itertools import product

import rtm_repair_memodaydory_capella as c
import torch
from rtm_repair_memodaydory_capella import az, g, y
from rtm_repair_memodaydory_gyro import k

SEEDS = range(1620301, 1620305)
ALPHA = (0, 0.125, 0.25, 0.5, 1)
LIMITS = (1 / 256, 1 / 64, None)


def forms(kind):
    """Collapse policies identical as affine functionals, including bit symmetries."""
    probe = torch.cat((torch.zeros(1, 4, dtype=g.DT), torch.eye(4, dtype=g.DT)), 0)
    payoffs = c.scores(probe, kind)
    labels = range(4 if kind == "joint" else 2)
    rows = set()
    for action in range(3):
        for letters in product(labels, repeat=1 if action == 0 else 2):
            answers = torch.zeros(5, 5, dtype=torch.long)
            start = 0 if not action else 2 * action - 1
            answers[:, start : start + len(letters)] = torch.tensor(letters)
            out = c.expected((answers, torch.full((5,), action)), payoffs)[:, -1]
            rows.add((out[0].item(), *(out[1:] - out[0]).tolist()))
    return torch.tensor(sorted(rows), dtype=g.DT)


def margin(base, kind):
    coeff = forms(kind)
    reward = base @ coeff[:, 1:].T + coeff[:, 0]
    top = reward.topk(2, 1).values
    return top[:, 0] - top[:, 1]


def include(gap, alpha, limit):
    if not alpha:
        return torch.zeros_like(gap, dtype=torch.bool)
    if limit is None:
        return torch.ones_like(gap, dtype=torch.bool)
    return gap <= limit + 1e-12


def calibrate(base, full, kind, truth):
    payoffs = c.scores(truth, kind)
    gap = margin(base, kind)
    start = c.expected(c.policy(base, kind), payoffs)[:, -1]
    candidates = []
    for alpha in ALPHA:
        estimate = base + alpha * (full - base)
        end = c.expected(c.policy(estimate, kind), payoffs)[:, -1]
        for limit in LIMITS if alpha else (None,):
            use = include(gap, alpha, limit)
            net = float(torch.where(use, end, start).mean())
            candidates.append(
                {"alpha": alpha, "limit": limit, "rows": int(use.sum()), "net": net}
            )

    def best(items):
        cutoff = max(item["net"] for item in items) - 1e-12
        return min(
            (item for item in items if item["net"] >= cutoff),
            key=lambda item: (item["rows"], item["alpha"]),
        )

    return {
        "gate": best(candidates),
        "constant": best([r for r in candidates if r["limit"] is None]),
    }


def train(seed):
    raw = y.train(seed)
    weights = {m: torch.tensor(v, dtype=g.DT) for m, v in raw.items()}
    gen = torch.Generator().manual_seed(seed * 100 + 31)
    grid = y.GRID[torch.randint(45, (2048,), generator=gen)]
    freq = k.counts(y.log(grid, 8, gen))
    truth = y.empirical(k.counts(y.log(grid, 64, gen)))
    base = y.apply(y.empirical(freq), weights["ridge"])
    net = g.network(seed)
    x, cal = k.features(freq)
    mem = g.memory(net, x)
    selected = {}
    for key in y.KEYS:
        full = (
            base
            + az.contrasts(
                net, mem, cal, freq, weights["residual." + key], key
            ).flatten(1)
            / 4
        )
        selected[key] = {kind: calibrate(base, full, kind, truth) for kind in c.KINDS}
    return {"params": raw, "selection": selected}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed: train(seed) for seed in SEEDS}, sort_keys=True, allow_nan=False
        )
    )
