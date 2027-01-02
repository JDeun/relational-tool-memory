"""ALBATROSS. Conditional address lookup inside a small Dory2, with layer substitution."""

import json

import rtm_repair_memodaydory_parrotfinch as c
import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_parrotfinch import D, l
from rtm_repair_memodaydory_wake import fixture
from torch.nn.functional import normalize

SEEDS = range(35501001, 35501009)
MODES = ("base", "early", "independent", "blind")
EYE = torch.eye(4, dtype=D)


def vector(rng):
    return normalize(torch.randn((8,), generator=rng, dtype=D), dim=0)


def context(g, u, rng):
    m = len(g)
    i = torch.arange(m)
    f = c.sign((m, 4), rng)
    data = f[:, :, None] * u + torch.randn((m, 4, 8), generator=rng, dtype=D)
    indices = c.uniform((m, 4, 4), rng).argsort(2)[:, :, :2]
    signs = c.sign((m, 4, 2), rng)
    key = torch.randint(4, (m,), generator=rng)
    tags = (3 * signs[:, :, :, None] * EYE[indices]).reshape(m, 4, 8)
    query = torch.cat((torch.zeros(m, 4, dtype=D), 3 * EYE[key]), 1)
    x = torch.cat((data, tags, query[:, None]), 1)
    branch = (g < 0).long()
    target = f[i, indices[i, key, branch]] * signs[i, key, branch]
    return x, target


def extract(x):
    i = torch.arange(len(x))
    key = x[:, -1, 4:].abs().argmax(1)
    tags = x[i, 4 + key].view(-1, 2, 4)
    pos = tags.abs().argmax(-1)
    sign = tags.gather(2, pos[:, :, None]).squeeze(-1).sign()
    obs = x[i[:, None], pos]
    return key, pos, sign, obs


def decode(x, axis):
    key, pos, sign, obs = extract(x)
    return key, pos, sign, sign * (obs @ axis).tanh()


def path(net, x):
    stack = [x]
    for j in range(5):
        stack.append(net.layer(stack[-1], j))
    return stack


def train(net, u, rng):
    x, labels = context(torch.ones(1024, dtype=D), u, rng)
    axes = []
    for h in path(net, x):
        _, _, sign, obs = extract(h)
        axes.append(
            normalize((obs[:, 0] * (labels * sign[:, 0])[:, None]).mean(0), dim=0)
        )
    return axes


def mix(pair, lam):
    return ((1 + lam) * pair[:, 0] + (1 - lam) * pair[:, 1]) / 2


def finish(net, x, j, val, add=False):
    h = x.clone()
    if add:
        h[:, -1, 0] += val
    else:
        h[:, -1, 0] = val
    states = [h]
    for k in range(j + 1, 5):
        states.append(net.layer(states[-1], k))
    return (*states, states[-1][:, -1, 0])


def original(net, x, axes):
    return decode(path(net, x)[-1], axes[-1])[-1][:, 0]


def replace(net, x, axes, lam=None):
    if lam is None:
        return original(net, x, axes)
    for j in (0, 1):
        x = net.layer(x, j)
    k, p, s, b = decode(x, axes[2])
    v = mix(b, lam)
    return k, p, s, b, v, *finish(net, x, 2, v)


def expanded(net, h, axis, lam):
    # Direct contraction of all addresses. No call to extract or mix.
    i = torch.arange(len(h))
    row = h[:, -1, 4:].abs().argmax(1)
    table = h[i, 4 + row].reshape(-1, 2, 4)
    mask = EYE[table.abs().argmax(2)] * table.sign()
    weights = torch.stack(((1 + lam) / 2, (1 - lam) / 2), 1)
    coeff = (mask * weights[:, :, None]).sum(1)
    z = ((h[:, :4] * axis).sum(-1).tanh() * coeff).sum(1)
    return finish(net, h, 2, z)


def trial(net, u, axes, mode, rng):
    rules, info = c.calibration(mode, rng)
    g, _, r, _ = c.generate(mode, 256, rng)
    bad = r.clone()
    bad[:, 0] *= -1
    lam = rules["policy"][c.index(r)].repeat_interleave(2)
    dirty = rules["policy"][c.index(bad)].repeat_interleave(2)
    oracle = c.theory(mode)[c.index(r)].repeat_interleave(2)
    x, f = context(g.repeat_interleave(2), u, rng)
    stack = path(net, x)
    obs = {j: decode(stack[j], axes[j]) for j in (0, 2, 4, 5)}
    vals = {j: mix(rec[-1], lam) for j, rec in obs.items()}
    h = stack[2]
    clean = replace(net, x, axes, lam)
    wrong = replace(net, x, axes, dirty)
    for memory, reference in ((lam, clean), (dirty, wrong), (lam, clean)):
        replay = replace(net, x, axes, memory)
        assert all(torch.equal(a, b) for a, b in zip(replay, reference, strict=True))
    ext = expanded(net, h, axes[2], lam)
    assert torch.equal(ext[-1] > 0, clean[-1] > 0)
    assert torch.equal(clean[4], vals[2])
    first = obs[5][-1][:, 0]
    arms = {
        "replace": clean[-1],
        "wrong": wrong[-1],
        "expand": ext[-1],
        "early": finish(net, x, 0, vals[0])[-1],
        "late": finish(net, stack[4], 4, vals[4])[-1],
        "adapter": finish(net, stack[3], 2, vals[2])[-1],
        "add": finish(net, stack[3], 2, vals[2], True)[-1],
        "off": finish(net, h, 2, mix(obs[2][-1], lam * 0))[-1],
        "inverted": finish(net, h, 2, mix(obs[2][-1], -lam))[-1],
        "base": first,
        "scalar": first * (1 + lam) / 2,
        "output": vals[5],
        "direct": vals[0],
        "inside": vals[2],
        "oracle": mix(obs[0][-1], oracle),
    }
    pred = (clean[-1] > 0).view(-1, 2)
    changed = int(((clean[-1] > 0) != (wrong[-1] > 0)).sum())
    routing = {}
    for j, row in obs.items():
        ok = (
            (row[0] == obs[0][0])
            & (row[1] == obs[0][1]).all(1)
            & (row[2] == obs[0][2]).all(1)
        )
        routing[str(j)] = int((~ok).sum())
    return {
        "switch": info["use"],
        "changed": changed,
        "routing": routing,
        "restore": True,
        "error": float((clean[-1] - ext[-1]).abs().max()),
        "arms": {
            k: l.counts(pred, (s > 0).view(-1, 2), (f > 0).view(-1, 2))
            for k, s in arms.items()
        },
    }


@torch.inference_mode()
def wiring(seed):
    rng = torch.Generator().manual_seed(seed + 100)
    cfg, w, _ = fixture(seed, rows=1, length=9)
    net = Dory(cfg, w, recurrent)
    u = vector(rng)
    axes = train(net, u, rng)
    x, f = context(torch.ones(512, dtype=D), u, rng)
    base = original(net, x, axes)
    assert torch.equal(base, replace(net, x, axes))
    return {
        "seed": seed,
        "general": int(((base > 0) == (f > 0)).sum()),
        "test": {k: trial(net, u, axes, k, rng) for k in MODES},
    }


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    test = {}
    for k in MODES:
        rows = [w["test"][k] for w in wires]
        test[k] = {
            "arms": l.reduce([t["arms"] for t in rows]),
            "error": max(t["error"] for t in rows),
            "changed": sum(t["changed"] for t in rows),
            "routing": {
                j: sum(t["routing"][j] for t in rows) for j in rows[0]["routing"]
            },
        }
    wins = {
        key: all(l.wins(test[mode]["arms"], key) for mode in MODES[:-1])
        for key in test["base"]["arms"]
    }
    benefit = wins["off"] and wins["base"]
    swap = benefit and all(wins[k] for k in ("adapter", "add", "output"))
    return {
        "wires": wires,
        "test": test,
        "wins": wins,
        "benefit": benefit,
        "swap": swap,
        "restored": True,
        "preserved": True,
        "candidate": swap and all(wins[k] for k in ("direct", "inside", "expand")),
        "general": sum(w["general"] for w in wires),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
