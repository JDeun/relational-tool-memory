"""PEPPER. Train each ANISE variant on the same sampled FENNEL observations."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import rtm_repair_memodaydory_anise as a
import torch

SEEDS = (1763201, 1763202, 1763203, 1763204)
STEPS = 320
BATCH = 64
WINDOW = 80


def pack(grids):
    """Condition the teacher's exact masses on each (history, q) separately."""
    histories, priors, targets = [], [], []
    for q in sorted(grids, key=Fraction):
        for row in grids[q]:
            histories.append(row["h"])
            priors.append(float(Fraction(q)))
            mass = [[Fraction(v) for v in branch] for branch in row["mass"]]
            total = sum(mass[0])
            if total <= 0 or any(v < 0 for branch in mass for v in branch):
                raise ArithmeticError("invalid history mass")
            if len(mass) != 13 or any(len(branch) != 4 for branch in mass):
                raise ValueError("expected four answers and six binary actions")
            if any(
                mass[i][k] + mass[i + 1][k] != mass[0][k]
                for i in range(1, 13, 2)
                for k in range(4)
            ):
                raise ArithmeticError("action marginals disagree with stop")
            targets.append([[float(v / total) for v in branch] for branch in mass])
    z = torch.tensor(histories, dtype=a.DT)
    q = torch.tensor(priors, dtype=a.DT)
    probs = torch.tensor(targets, dtype=a.DT)
    return z, q, probs[:, 0], probs[:, 1:].reshape(-1, 6, 2, 4)


def batches(grids, seed, steps=STEPS):
    """Draw histories uniformly, then an action and its conditional observation."""
    rng = torch.Generator().manual_seed(113 * seed + 17)
    full = pack(grids)
    n = steps * BATCH
    idx = torch.randint(len(full[0]), (n,), generator=rng)
    z, q, now, links = (v[idx] for v in full)
    actions = torch.randint(6, (n,), generator=rng)
    rows = torch.arange(n)
    chosen = links[rows, actions]
    marginal = chosen.sum(-1)
    p_minus = marginal[:, 0] / marginal.sum(-1)
    signs = (torch.rand(n, generator=rng, dtype=a.DT) >= p_minus).long()
    later = chosen[rows, signs]
    later = later / later.sum(-1, keepdim=True)
    tensors = (z, q, actions, signs, now, links, later)
    return [tuple(v[i : i + BATCH] for v in tensors) for i in range(0, n, BATCH)]


def train(device, seed):
    stack = a.r.a.t.make(seed)
    initial = a.r.parameters(seed)
    samples = batches(device["grids"], seed)
    models = {}
    for mode in a.MODES:
        params = [v.detach().clone().requires_grad_() for v in initial]
        optimizer = torch.optim.Adam(params, lr=0.01, foreach=False)
        costs = []
        for batch in samples:
            optimizer.zero_grad(set_to_none=True)
            obj = a.loss(stack, params, mode, batch, exact=True)
            costs.append(obj.detach())
            obj.backward()
            optimizer.step()
        models[mode] = {
            "params": [v.detach().tolist() for v in params],
            "loss": torch.stack(costs).reshape(-1, WINDOW).mean(1).tolist(),
        }
    return {"device": device["seed"], "seed": seed, "models": models}


if __name__ == "__main__":
    a.r.a.t.setup()
    teachers = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(
        json.dumps(
            [train(d, s) for d, s in zip(teachers, SEEDS, strict=True)],
            sort_keys=True,
            allow_nan=False,
        )
    )
