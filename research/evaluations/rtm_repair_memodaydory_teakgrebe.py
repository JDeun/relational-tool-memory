"""A stored address selects a physical key. Contract only the terminal write."""

import json
import math

import numpy as np
import rtm_repair_memodaydory_marblekiwi as m
import torch

b, w, f, l = m.b, m.w, m.f, m.f.l
SEEDS = range(103501001, 103501007)


def route(args, s, x, gain, direct=False, offset=0):
    _, k, v, _, beta = args
    if not direct:
        t = s.clone()
        t[:, :, 0] += x
        x = t[:, :, 0] - s[:, :, 0]
    idx = ((x[:, :, 0] * 12).round().long() - 1 + offset) % 3
    rows = (torch.arange(len(s))[:, None], 7, idx, torch.arange(4)[None, :])
    key = k[rows]
    strength = beta[rows][..., None]
    residual = v[rows] - (
        w.project(s, key) + key[:, :, :1] * x if direct else w.project(t, key)
    )
    norm = key.norm(dim=-1, keepdim=True)
    axis = torch.zeros_like(key)
    axis[:, :, 0] = 1
    u = torch.where(norm > 1e-12, key / norm.clamp_min(1e-12), axis)
    step = (
        gain
        * strength
        * (1 - strength)
        * key[:, :, :1].tanh()
        * residual[:, :, 1:].tanh()
    )
    out = torch.cat([x[:, :, :1], x[:, :, 1:] * (1 + step)], -1)
    return u, out, idx


def tail(args, s, x, gain, direct=False, offset=0, terminal=True, trace=False):
    q, k, v, _, beta = args
    u, val, idx = route(args, s, x, gain, direct, offset)
    if not direct:
        ref = w.project(s, u)
        s = s + w.outer(u, val)
    errors = []
    query = q[:, 7]
    for j in range(3):
        key = k[:, 7, j]
        dot = l.dot(key, u)
        change = v[:, 7, j] - w.project(s, key)
        if not direct:
            val = w.project(s, u) - ref
        if trace:
            errors.append(change - dot * val if direct else change)
        step = beta[:, 7, j, :, None] * (change if direct else change + dot * val)
        if terminal and j == 2:
            last = w.read(s, query) + l.dot(query, key) * step / math.sqrt(3)
            s = None
            break
        s = s + w.outer(key, step)
        if not direct:
            ref = ref + dot * step
    else:
        last = w.read(s, query)
        if not direct:
            val = w.project(s, u) - ref
    if not direct:
        last = last - l.dot(query, u) * val / math.sqrt(3)
    last = torch.where((k != 0).any(dim=(1, 2, 4))[..., None], last, 0.0)
    return last, val, s, idx, errors


def circuit(args, x, gain, direct=False, offset=0, terminal=True):
    s, _, reads = f.prefix(args)
    y, out, *_ = tail(args, s, x, gain, direct, offset, terminal)
    return torch.stack([*reads, y], 1), out


def trial(seed):
    rng = np.random.default_rng(seed)
    args, _ = f.draw(seed)
    s, _, _ = f.prefix(args)
    x = b.vec(m.features(rng.dirichlet(np.ones(22), len(s)), 0.88))

    def calc(val=x, direct=False, terminal=False):
        return tail(args, s, val, 1.0, direct, 0, terminal, True)

    y, out, t, idx, log = calc()
    z, ref, clean, j, raw = calc(direct=True)
    u, _, _ = route(args, s, x, 1.0)

    def err(p, q):
        return float(abs(p - q).max())

    errors = [
        err(y, z),
        err(out, ref),
        err(t, clean + w.outer(u, out)),
        err(torch.stack(log), torch.stack(raw)),
        err(out[:, :, 0], x[:, :, 0]),
    ]
    for direct in (True, False):
        a, o, state, h, _ = calc(direct=direct, terminal=True)
        assert state is None and torch.equal(idx, h) and torch.equal(idx, j)
        errors.extend([err(a, y), err(o, out)])
    move = x.clone()
    move[:, :, 0] += 1 / 12
    # Wrap address eleven to three, retaining a cyclic change of key.
    move[:, :, 0] = torch.where(move[:, :, 0] > 0.95, 3 / 12, move[:, :, 0])
    y2, out2, _, idx2, log2 = calc(move)
    errors.append(err(y2, y))
    assert max(errors) < 1.0e-10
    counts = [
        int((idx2 != idx).sum()),
        int(((out2[:, :, 1] - out[:, :, 1]).abs() > 1e-10).sum()),
    ]
    counts.extend(
        int(((a - b).abs().amax(-1) > 1e-10).sum())
        for a, b in zip(log, log2, strict=True)
    )
    return {"err": errors, "counts": counts}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
