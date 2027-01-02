"""ELM. Distil a finite controlled history into a causal action and answer model."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_ash as ash
import rtm_repair_memodaydory_larch as larch
import torch
import torch.nn.functional as F

DT = ash.DT
MODELS = ("v", "q", "direct", "output")
SEEDS = (1743401, 1743402, 1743403)
BATCH = 96
STEPS = 384


def parameters(seed):
    rng = torch.Generator().manual_seed(83 * seed + 11)

    def weight(a, b):
        return torch.randn(a, b, generator=rng, dtype=DT) / a**0.5

    return [
        weight(8, 64),
        torch.zeros(64, dtype=DT),
        weight(64, 6),
        torch.zeros(6, dtype=DT),
        weight(8, 9),
        torch.zeros(9, dtype=DT),
    ]


def encode(params, visible, prior):
    w, b, v, c, _, _ = params
    x = torch.cat((visible, 2 * prior[:, None] - 1), 1)
    return (x @ w + b).tanh() @ v + c


def evaluate(params, stack, state, tokens, delta, model, exact=False):
    if model in ("v", "q"):
        h, updated = larch.step(stack, state, tokens, delta, model, direct=exact)
    elif model in ("direct", "output"):
        h = F.pad(delta, (0, 2))
        updated = state
        if model == "output":
            base, updated = ash.step(
                stack, state, 4, tokens, torch.zeros_like(delta), "literal"
            )
            h = h + base
    else:
        raise ValueError("unknown controller")
    return h @ params[-2] + params[-1], updated


def codes(z, index):
    return (z.long() + 1) @ (3 ** torch.arange(7)) + 2187 * index


def table(policies):
    target = torch.full((9 * 2187, 5), -1.0, dtype=DT)
    for i, policy in enumerate(policies):
        rows = policy["targets"]
        z = torch.tensor([r[0] for r in rows])
        k = codes(z, i)
        if k.unique().numel() != 264:
            raise ValueError("incomplete teaching grid")
        dist = torch.tensor([r[2] for r in rows], dtype=DT)
        target[k, 0] = torch.tensor([r[1] for r in rows], dtype=DT)
        target[k, 1:] = dist / dist.sum(1, keepdim=True)
    return target


def batches(seed, targets, steps=STEPS):
    rng = torch.Generator().manual_seed(101 * seed + 19)
    n = BATCH * steps
    signed = (2 * torch.randint(2, (n, 5), generator=rng) - 1).to(DT)
    idx = torch.randint(9, (n,), generator=rng)
    actions = torch.rand(n, 4, generator=rng, dtype=DT).argsort(1)[:, :2] + 1
    obs = F.pad(signed[:, :3], (0, 4))
    tokens = torch.full((n,), 4, dtype=torch.long)
    rows = []
    for depth in range(3):
        target = targets[codes(obs, idx)]
        if torch.any(target[:, 0] < 0):
            raise ValueError("unknown teacher state")
        rows.append((obs, idx.to(DT) / 8, tokens, target))
        if depth < 2:
            obs, tokens = ash.reveal(obs, actions[:, depth], signed[:, 3 + depth])
    return [
        tuple(tuple(x[i : i + BATCH] for x in r) for r in rows)
        for i in range(0, n, BATCH)
    ]


def loss(params, stack, rows, model):
    caches = ash.initial(stack, len(rows[0][0]))
    value = 0
    for depth, (z, q, tokens, y) in enumerate(rows):
        write = encode(params, z, q)
        result, caches = evaluate(params, stack, caches, tokens, write, model)
        value = value + F.cross_entropy(result[:, 5:], y[:, 1:])
        if depth < 2:
            mask = F.pad(z[:, 3:].bool(), (1, 0))
            value = value + F.cross_entropy(
                result[:, :5].masked_fill(mask, -torch.inf), y[:, 0].long()
            )
    return value


def train(device, seed):
    stack = ash.t.make(seed)
    batch = batches(seed, table(device["policies"]))
    models = {}
    for key in MODELS:
        params = [w.requires_grad_() for w in parameters(seed)]
        opt = torch.optim.Adam(params, lr=0.02, foreach=False)
        costs = []
        for rows in batch:
            opt.zero_grad(set_to_none=True)
            obj = loss(params, stack, rows, key)
            obj.backward()
            opt.step()
            costs.append(obj.detach())
        models[key] = {
            "params": [w.detach().tolist() for w in params],
            "loss": torch.stack(costs).reshape(4, -1).mean(1).tolist(),
        }
    return {"seed": seed, "device": device["seed"], "models": models}


if __name__ == "__main__":
    ash.t.setup()
    source = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [train(row, s) for row, s in zip(source, SEEDS, strict=True)],
            allow_nan=False,
            sort_keys=True,
        )
    )
