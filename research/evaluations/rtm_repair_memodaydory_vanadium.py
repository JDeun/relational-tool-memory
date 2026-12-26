"""VANADIUM. Identify singleton or pair support from six anonymous fields."""

import json
from itertools import combinations

import rtm_repair_memodaydory_ruthenium as r
import torch

DT = r.DT
SEEDS = (1724101, 1724102, 1724103)


def draw(seed, n=r.c.N):
    generator = torch.Generator().manual_seed(seed * 100 + 4)

    def flip(k, p):
        return 2 * (torch.rand(n, k, generator=generator, dtype=DT) < p).long() - 1

    a, b, w = flip(3, 0.5).unbind(1)
    causes = torch.cat(
        (
            a[:, None] * flip(3, 3 / 4),
            b[:, None] * flip(3, 7 / 8),
            torch.ones(n, 3, dtype=torch.long),
        ),
        1,
    )
    u = flip(9, 0.5)
    x = u * flip(9, 9 / 10)
    y = u * causes * w[:, None] * flip(9, 7 / 8)
    logs = (x * y).view(n, 3, 3)
    order = torch.randperm(6, generator=generator)
    return logs, order, torch.stack([a, b, a * b, w], 1)


def families(fields):
    groups = []
    for i in range(fields.size(1)):
        for group in groups:
            if torch.equal(fields[:, i], fields[:, group[0]]):
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def discover(fields, truth):
    groups = families(fields)
    inputs = torch.sign(fields[:, [u[0] for u in groups]].sum(2))
    if (inputs == 0).any():
        raise ValueError("non-odd training inputs")
    subsets = [p for n in (1, 2) for p in combinations(range(len(groups)), n)]
    votes = torch.stack([inputs[:, list(p)].prod(1) for p in subsets], 1)
    corr = votes.T @ truth
    selected = []
    for col in corr.T:
        j = int(col.abs().argmax())
        selected.append((subsets[j], 1 if int(col[j]) >= 0 else -1))
    return groups, selected, corr.tolist()


def factors(levels, rule):
    return torch.stack([d * (levels[:, list(s)] / 3).prod(1) for s, d in rule], 1)


def stored(x, w):
    return x[:, :, None, None, None] * w[:96].view(4, 4, 3, 2)


def predict(stack, x, w, direct=False):
    return r.c.head(r.routed(stack, stored(x, w), direct), w)


def linear(x, w):
    return (x * w[:4] + w[4:]).tanh()


def fit(stack, x, n, v, seed, kind):
    ini = r.c.initialize(seed, "site0")
    base = ini[:8] if kind == "linear" else torch.cat([ini[:96], ini[-9:]])
    w = base.requires_grad_()
    opt = torch.optim.Adam([w], lr=0.025, foreach=False)
    for _ in range(320):
        opt.zero_grad(set_to_none=True)
        y = linear(x, w) if kind == "linear" else predict(stack, x, w)
        loss = r.c.mse(y, n, v)
        loss.backward()
        opt.step()
    w = w.detach()
    y = linear(x, w) if kind == "linear" else predict(stack, x, w)
    return w.tolist(), float(r.c.mse(y, n, v))


def train(seed):
    logs, order, truth = draw(seed)
    fields = logs[:, order // 2]
    groups, rule, corr = discover(fields, truth)
    # Compress only after selection. Aggregation uses the anonymous group order.
    if len(groups) != 3 or any(len(g) != 2 for g in groups):
        raise ArithmeticError("indistinguishable source groups")
    totals = fields[:, [g[0] for g in groups]].sum(2)
    n, v = r.c.collapse(totals, truth)
    x = factors(torch.tensor(r.c.GRID, dtype=DT), rule)
    stack = r.t.make(seed)
    weights = {}
    loss = {}
    for k in ("split", "linear"):
        weights[k], loss[k] = fit(stack, x, n, v, seed, k)
    return {
        "seed": seed,
        "order": order.tolist(),
        "groups": groups,
        "rule": rule,
        "correlation": corr,
        "counts": n.tolist(),
        "sums": v.tolist(),
        "weights": weights,
        "loss": loss,
    }


if __name__ == "__main__":
    r.t.setup()
    print(json.dumps([train(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
