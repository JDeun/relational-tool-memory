"""Intervene on token three and read the shared state after token four."""

import json
import math
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_fireplover as b
import torch
from rtm_repair_memodaydory_model import Dory, recurrent, unit

SEEDS = range(94701001, 94701005)
EPS = 1 / 8


class Plan(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    decay: torch.Tensor
    beta: torch.Tensor
    pre: torch.Tensor
    innovation: torch.Tensor
    normal: torch.Tensor
    baseline: torch.Tensor
    full: torch.Tensor


def project(x, k):
    return (x * k[..., None]).sum(-2)


def outer(k, v):
    return k[..., None] * v.unsqueeze(-2)


def read(x, q):
    return project(x, q) / math.sqrt(q.shape[-1])


def capture(base, x):
    args = []

    def ordinary(*a):
        q, k, v, d, beta = a
        y = recurrent(*a)
        args.append(
            (
                unit(q).repeat_interleave(2, dim=-2),
                unit(k).repeat_interleave(2, dim=-2),
                v,
                d.exp(),
                beta,
                y,
            )
        )
        return y

    full = Dory(base.c, base.w, ordinary).layer(x, 2)
    q, k, v, d, bet, y = args[0]
    assert q.shape[1:] == (4, 4, 3) and v.shape[1:] == (4, 3, 4, 2)
    s = q.new_zeros((len(x), 4, 3, 2))
    for t in range(3):
        s = s * d[:, t, :, None, None]
        for j in range(3):
            key = k[:, t, j]
            error = v[:, t, j] - project(s, key)
            if t == j == 2:
                normal = s + outer(key, bet[:, t, j, :, None] * error)
                return Plan(q, k, v, d, bet, s, error, normal, y, full)
            s = s + outer(key, bet[:, t, j, :, None] * error)
    raise AssertionError


def write(p, r, eps=EPS):
    g = p.beta[:, 2, 2]
    beta = g + eps * g * (1 - g) * r
    return p.pre + outer(p.k[:, 2, 2], beta[..., None] * p.innovation)


def tail(p, state):
    s = state * p.decay[:, 3, :, None, None]
    pred = []
    states = []
    for j in range(3):
        key = p.k[:, 3, j]
        v = project(s, key)
        pred.append(v)
        s = s + outer(key, p.beta[:, 3, j, :, None] * (p.v[:, 3, j] - v))
        states.append(s)
    return s, torch.stack(pred, 1), torch.stack(states, 1)


def propagate(p, eps=EPS):
    g = p.beta[:, 2, 2]
    amp = (eps * g * (1 - g))[..., None] * p.innovation
    z = p.k[:, 2, 2] * p.decay[:, 3, :, None]
    path = []
    for j in range(3):
        key = p.k[:, 3, j]
        z = z - key * (p.beta[:, 3, j] * (key * z).sum(-1))[..., None]
        path.append(outer(z, amp))
    return torch.stack(path, 1)


def patch(base, x, p, state, final):
    def replay(*_):
        y = p.baseline.clone()
        y[:, 2] = read(state, p.q[:, 2])
        y[:, 3] = read(final, p.q[:, 3])
        return y

    return Dory(base.c, base.w, replay).layer(x, 2)


def trial(seed):
    rng = np.random.default_rng(seed)
    base, head, _ = b.i.fit(seed, rng)
    seq, y = b.i.j.queries(rng, 512)
    x = base.layer(base.layer(seq, 0), 1)
    r = b.vec(rng.uniform(-1, 1, (len(x), 4)))
    p = capture(base, x)
    source = write(p, r)
    s0, a, t = tail(p, p.normal)
    s1, u, v = tail(p, source)
    delta = propagate(p)
    pred = read(delta[:, -1], p.q[:, 3])
    zero = write(p, 0 * r)
    assert torch.equal(zero, p.normal)

    # Each replay receives the state alone. The controller is outside the suffix.
    def replay(state):
        z = tail(p, state)[0]
        return patch(base, x, p, state, z)[:, -1] @ head

    off, on = replay(p.normal), replay(source)
    assert torch.equal(off, replay(zero.clone())) and torch.equal(
        on, replay(source.clone())
    )
    err = max(
        float(d.abs().max())
        for d in (
            v - t - delta * r[:, None, :, None, None],
            read(s1, p.q[:, 3]) - read(s0, p.q[:, 3]) - r[..., None] * pred,
            off - p.full[:, -1] @ head,
        )
    )
    assert err < 1e-10
    size = pred.norm(dim=-1)
    return {
        "error": err,
        "general": [int((q.sign() == y).sum()) for q in (off, on)],
        "flips": int((off.sign() != on.sign()).sum()),
        "changed": [
            int(((a - u)[:, j].abs().amax((1, 2)) > 1e-12).sum()) for j in range(3)
        ],
        "small": [int((size < th).sum()) for th in (1e-8, 1e-6, 1.0e-4)],
        "median": float(size.median()),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
