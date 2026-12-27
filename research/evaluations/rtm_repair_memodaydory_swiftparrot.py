"""SWIFTPARROT. Measure only when a missing reading can change a future decision."""

import json
import math
from itertools import permutations, product

import torch
from rtm_repair_memodaydory_titspinetail import GRID, D, encode, pf, prior

SEEDS = range(37101001, 37101013)
PRICE = (1, 2, 2, 4)
SETUP = 512 * (9 + 1 + 1) + 23
HISTORY = 1 / 4 + 1 / 16 + 1 / 20
DIGITS = list(product((-1, 0, 1), repeat=4))
ROOT = (0,) * 4
SLOTS = sorted(DIGITS, key=lambda p: p.count(0))
MATCH = torch.stack(
    [((pf.r.ROWS == torch.tensor(k)) | (torch.tensor(k) == 0)).all(1) for k in SLOTS]
)
SUPPORT = MATCH.double().T
ORDERS = list(permutations(range(4)))
SUBSET = [sum(1 << k for k, x in enumerate(p) if x != 0) for p in SLOTS]
SUBMASK = torch.nn.functional.one_hot(torch.tensor(SUBSET), 16).double()
ROUTES = torch.zeros(16, len(ORDERS), dtype=D)
for j, order in enumerate(ORDERS):
    bits = 0
    for k in order:
        ROUTES[bits, j] = PRICE[k]
        bits |= 1 << k


def decision_tree(p, q, votes, protect):
    # p assigns probabilities for planning. q is evaluation only.
    mp = p @ SUPPORT
    mq = q @ SUPPORT
    flags = votes.double() @ SUPPORT
    mixed = (flags > 0) & (flags < SUPPORT.sum(0))
    unsafe = mixed.any(1)
    more = unsafe if protect else mixed[:, 0]
    fixed_p = ((mp * more) @ SUBMASK) @ ROUTES
    fixed_q = ((mq * more) @ SUBMASK) @ ROUTES
    idx = fixed_p.argmin(1, keepdim=True)
    fixed = torch.stack((fixed_p.gather(1, idx)[:, 0], fixed_q.gather(1, idx)[:, 0]), 1)
    dp = {}
    for j, k in enumerate(SLOTS):
        if 0 not in k:
            dp[k] = p.new_zeros((len(p), 3))
            continue
        costs = []
        mass = torch.stack((mp[:, j], mq[:, j], torch.zeros_like(mp[:, j])), 1)
        for i, x in enumerate(k):
            if x:
                continue
            lo = k[:i] + (-1,) + k[i + 1 :]
            hi = k[:i] + (1,) + k[i + 1 :]
            costs.append(mass * PRICE[i] + dp[lo] + dp[hi])
        choices = torch.stack(costs, 1)
        opt = choices[:, :, 0].argmin(1)
        selected = choices[torch.arange(len(p)), opt]
        stop = torch.zeros_like(selected)
        stop[:, 2] = mq[:, j] * unsafe[:, j]
        dp[k] = torch.where(more[:, j, None], selected, stop)
    ans = dp[ROOT]
    assert (ans[:, 0] <= fixed[:, 0] + 1e-11).all()
    if protect:
        assert (ans[:, 2] == 0).all()
    return torch.cat((ans, fixed), 1)


def trials(seeds):
    matrices = []
    actual = []
    wires = []
    for i, seed in enumerate(seeds):
        rng = torch.Generator().manual_seed(seed)
        edge = pf.PAIRS[i % 6]
        for mode in pf.MODES:
            d, y = pf.controls(512, rng, edge, mode)
            label, _, models = pf.fit(d, y)
            matrices.append(models["learned"][encode(GRID)])
            actual.append(pf.actual(edge, mode)[encode(GRID)])
            wires.append({"seed": seed, "mode": mode, "model": label})
    return torch.stack(matrices), torch.stack(actual), wires


def plans(matrices, actual):
    means = (-7, -4, -1, 1, 4, 7)
    x = torch.tensor(list(product((-4, 4), means, means)), dtype=D) / 8
    w = torch.stack([prior(x[:, 0] * s, x[:, 1:]) for s in (1, 0, -1)], 1)

    def joint(w, m):
        return torch.einsum("cah,whk->wcak", w, m).flatten(0, 1)

    allp = joint(w, matrices)
    votes = joint(w * GRID[:, 3], matrices) / allp > 1e-12
    pred = allp[:, 0]
    q = joint(w, actual)[:, 0]
    real = joint(w * GRID[:, 3], actual)[:, 0]
    correct = ((q + real * (2 * votes[:, 0].double() - 1)) / 2).sum(1, keepdim=True)
    assert (q.sum(-1) - 1).abs().max() < 1e-12
    return (
        torch.cat(
            [correct]
            + [decision_tree(pred, q, votes, protect) for protect in (False, True)],
            1,
        )
        .reshape(len(matrices), 72, -1)
        .mean(1)
    )


def thresholds(cost):
    out = {}
    for h in (0.0, 0.5, 2.0):
        gain = 9 - cost - h
        out[str(h)] = {
            "same": 1 if gain > 0 else None,
            "free": math.floor(SETUP / (9 - HISTORY - cost - h)) + 1
            if 9 - HISTORY - cost - h > 0
            else None,
        }
    return out


def study(seeds=SEEDS):
    learned, actual, wires = trials(seeds)
    res = plans(learned, actual)
    keys = ["correct"] + [
        prefix + "_" + k
        for prefix in ("now", "edits")
        for k in ("estimate", "cost", "ambiguous", "order_estimate", "order_cost")
    ]
    for row, v in zip(wires, res, strict=True):
        row.update(dict(zip(keys, v.tolist(), strict=True)))
    out = {}
    for mode in pf.MODES:
        rows = [w for w in wires if w["mode"] == mode]
        r = {k: sum(w[k] for w in rows) / len(rows) for k in keys}
        r["thresholds"] = thresholds(r["edits_cost"])
        r["worst"] = max(w["edits_cost"] for w in rows)
        out[mode] = r
    return {
        "wires": wires,
        "test": out,
        "passed": all(
            r["edits_cost"] < 9 and r["edits_ambiguous"] == 0 for r in out.values()
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
