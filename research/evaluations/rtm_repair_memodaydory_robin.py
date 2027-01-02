"""ROBIN. Learn to carry a relation across asynchronous observations."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import rtm_repair_memodaydory_ash as a
import rtm_repair_memodaydory_osprey as o
import torch
import torch.nn.functional as F

DT = a.DT
SEEDS = (1753201, 1753202, 1753203)
MODES = {"mid": 2, "late": 4, "output": -1, "direct": -2}
STEPS = 320
BATCH = 64


def parameters(seed):
    rng = torch.Generator().manual_seed(91 * seed + 3)

    def weight(n, m):
        return torch.randn(n, m, dtype=DT, generator=rng) / n**0.5

    return [
        weight(13, 48),
        torch.zeros(48, dtype=DT),
        weight(48, 12),
        torch.zeros(12, dtype=DT),
        weight(14, 4),
        torch.zeros(4, dtype=DT),
        weight(14, 24),
        torch.zeros(24, dtype=DT),
    ]


def update(params, old, z, q, depth, treatment="trained"):
    onehot = (torch.arange(3) == depth).to(DT).expand(len(z), -1)
    if treatment == "forget":
        old = old * 0
    x = torch.cat([old, z, onehot, (2 * q - 1)[:, None]], 1)
    v = (x @ params[0] + params[1]).tanh() @ params[2] + params[3]
    new, raw = v.chunk(2, 1)
    gate = raw.sigmoid()
    if treatment == "fixed":
        gate = gate * 0 + 0.25
    elif treatment == "clear":
        gate = gate * 0
    elif treatment == "flipgate":
        gate = 1 - gate
    elif treatment not in ("trained", "off", "invert", "forget"):
        raise ValueError("unknown gate")
    write = new if depth == 0 else gate * old + (1 - gate) * new
    if treatment == "off":
        write = write * 0
    elif treatment == "invert":
        write = -write
    return write, gate


def step(stack, params, mode, state, z, q, depth, exact=False, treatment="trained"):
    site = MODES[mode]
    old = state if mode == "direct" else o.recover(state)
    write, g = update(params, old, z, q, depth, treatment)
    if mode == "direct":
        state = write
        h = F.pad(write, (0, 8))
    else:
        token = torch.full((len(z),), 4 + depth, dtype=torch.long)
        x, state = o.step(stack, state, site, token, write, direct=exact)
        h = torch.cat([o.recover(state), x], 1)
    ans = h @ params[4] + params[5]
    links = (h @ params[6] + params[7]).reshape(-1, 3, 8)
    return state, ans, links, g


def start(stack, n, mode):
    return torch.zeros(n, 6, dtype=DT) if mode == "direct" else o.initial(stack, n)


def choose(ans, links, copy, force=False):
    probs = links.softmax(-1).reshape(-1, 3, 2, 4)
    values = probs.amax(-1).sum(-1)
    if force:
        return values.argmax(1) + 1
    stop = ans.softmax(-1).amax(1)
    vals = values.clone()
    vals[copy, 0] = stop[copy]
    return torch.cat((stop[:, None], vals - 1 / 64), 1).argmax(1)


def pack(grids):
    records = [(float(Fraction(q)), v) for q, rows in grids.items() for v in rows]
    q = torch.tensor([p for p, _ in records], dtype=DT)
    z = torch.tensor([v["history"] for _, v in records], dtype=DT)
    z[:, 5] = 2 * z[:, 5] - 1
    mass = torch.tensor([v["mass"] for _, v in records], dtype=DT)
    probs = mass / mass[:, 0].sum(1)[:, None, None]
    links = probs[:, 1:].reshape(-1, 3, 2, 4)
    if not torch.allclose(links.sum(2), probs[:, 0, None, :]):
        raise ArithmeticError("inconsistent expected marginals")
    return z, q, probs[:, 0], links


def batches(grids, seed, steps=STEPS):
    rng = torch.Generator().manual_seed(113 * seed + 17)
    full = pack(grids)
    n = steps * BATCH
    idx = torch.randint(len(full[0]), (n,), generator=rng)
    z, q, now, links = [v[idx] for v in full]
    actions = torch.randint(3, (n,), generator=rng)
    block = links[torch.arange(n), actions]
    signs = (torch.rand(n, generator=rng, dtype=DT) >= block[:, 0].sum(-1)).long()
    # If an off-support response is impossible, rounding cannot make it observable.
    signs = torch.where(block[:, 1].sum(-1) == 0, 0, signs)
    later = block[torch.arange(n), signs]
    if not (later.sum(-1) > 0).all():
        raise ArithmeticError("unreachable observation")
    later = later / later.sum(-1, keepdim=True)
    obs = F.one_hot(actions, 3).to(DT) * (2 * signs[:, None] - 1)
    return [
        tuple(t[i : i + BATCH] for t in (z, q, obs, now, links.flatten(2), later))
        for i in range(0, n, BATCH)
    ]


def loss(stack, params, mode, batch, exact=True):
    z, q, obs, now, links, later = batch
    state = start(stack, len(z), mode)
    state, *_ = step(stack, params, mode, state, z[:, :3], q, 0, exact)
    state, ans, dist, _ = step(stack, params, mode, state, z[:, 3:], q, 1, exact)
    _, end, _, _ = step(stack, params, mode, state, obs, q, 2, exact)
    return (
        F.cross_entropy(ans, now)
        + F.cross_entropy(dist.flatten(0, 1), links.flatten(0, 1))
        + F.cross_entropy(end, later)
    )


def train(data, seed):
    stack = a.t.make(seed)
    batch = batches(data["grids"]["product"], seed)
    models = {}
    for mode in MODES:
        params = [v.requires_grad_() for v in parameters(seed)]
        opt = torch.optim.Adam(params, lr=0.01, foreach=False)
        costs = []
        for inputs in batch:
            opt.zero_grad(set_to_none=True)
            obj = loss(stack, params, mode, inputs)
            obj.backward()
            opt.step()
            costs.append(obj.detach())
        models[mode] = {
            "params": [v.detach().tolist() for v in params],
            "loss": torch.stack(costs).reshape(4, -1).mean(1).tolist(),
        }
    return {"seed": seed, "device": data["seed"], "models": models}


if __name__ == "__main__":
    a.t.setup()
    teachers = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [train(d, s) for d, s in zip(teachers, SEEDS, strict=True)],
            sort_keys=True,
            allow_nan=False,
        )
    )
