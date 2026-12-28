"""Addressed signed interactions in one physical row of the recurrent matrix."""

import json
import math

import numpy as np
import rtm_repair_memodaydory_birchcanary as gen
import torch

fit = gen.fit
f = fit.memory
b, w = fit.b, f.w
SEEDS = range(101901001, 101901007)
MASK = np.array([sum(1 << i for i in s) for s, _ in gen.a0.RULES[1::2]])
ORDER = np.array([int(i).bit_count() for i in MASK])
W = np.array([gen.f.S[:, s].prod(-1) for s, _ in gen.a0.RULES[1::2]])


def features(p, rho, k=4):
    score = (p[:, 1::2] - p[:, ::2]) * rho**ORDER
    idx = np.argsort(-abs(score), axis=-1, kind="stable")[:, :k]
    return np.stack([(idx + 1) / 12, np.take_along_axis(score, idx, 1)], -1)


def read(x, bits):
    addr = np.rint(x[:, :, 0] * 12).astype(int) - 1
    if np.any((addr < 0) | (addr >= 11)):
        raise ValueError("invalid address")
    amp = x[:, :, 1]
    amp = amp / np.maximum(1.0, abs(amp).sum(1, keepdims=True) + 1.0e-9)
    polarity = W.T[gen.f.index(bits)]
    signed = amp * np.take_along_axis(polarity, addr, 1)
    return (1 + np.einsum("ij,ijk->ik", signed, W[addr])) / 16


def tail(args, s, x, lam, direct=False, trace=False):
    q, k, v, _, beta = args
    ref = s[:, :, 0].clone()
    s = s.clone()
    if not direct:
        s[:, :, 0] += x
    errors = []
    for j in range(3):
        if not direct:
            x = s[:, :, 0] - ref
        key = k[:, 7, j]
        rate = beta[:, 7, j, :, None]
        c = key[:, :, :1]
        delta = v[:, 7, j] - w.project(s, key)
        changed = delta - c * x if direct else delta
        base = delta if direct else delta + c * x
        if trace:
            errors.append(changed)
        extra = (
            lam * rate * (1 - rate) * c.tanh() * changed[:, :, 1:].tanh() * x[:, :, 1:]
        )
        step = rate * base
        s = s + w.outer(key, step)
        if direct:
            x = torch.cat((x[:, :, :1], x[:, :, 1:] + extra), -1)
        else:
            s[:, :, 0, 1:] += extra
            ref = ref + c * step
    if not direct:
        x = s[:, :, 0] - ref
    last = w.read(s, q[:, 7])
    if not direct:
        last -= q[:, 7, :, :1] * x / math.sqrt(3)
    last = torch.where((k != 0).any(dim=(1, 2, 4))[..., None], last, 0.0)
    return last, x, s, errors


def circuit(args, x, lam, direct=False):
    s, _, reads = f.prefix(args)
    last, x, _, _ = tail(args, s, x, lam, direct)
    return torch.stack([*reads, last], 1), x


def trial(seed):
    rng = np.random.default_rng(seed)
    args, _ = f.draw(seed)
    s, _, _ = f.prefix(args)
    p = rng.dirichlet(np.full(22, 0.3), len(s))
    rho = rng.uniform(0.55, 0.95)
    x = b.vec(features(p, rho))
    bits = gen.c.drawsign(rng, (len(s), 4))
    dist = read(features(p, rho, 11), bits)
    err = [float(abs(dist - fit.t.tables(gen.f.kernel(rho), p @ gen.P, bits)).max())]
    diff = []
    for lam in (0.0, 1.0, -1.0):
        y, out, t, log = tail(args, s, x, lam, trace=True)
        h, r, clean, obs = tail(args, s, x, lam, True, True)
        clean[:, :, 0] += r

        def delta(u, v):
            return float(abs(u - v).max())

        err.extend(
            [
                delta(y, h),
                delta(t, clean),
                delta(r, out),
                delta(torch.stack(log), torch.stack(obs)),
                delta(out[:, :, 0], x[:, :, 0]),
            ]
        )
        if not lam:
            err.append(
                float(abs(read(out.numpy(), bits) - read(x.numpy(), bits)).max())
            )
        other = x.clone()
        other[:, :, 1] *= -1
        _, _, _, after = tail(args, s, other, lam, trace=True)
        diff.append(
            [
                int(((i - j).abs().amax((-1, -2)) > 1e-10).sum())
                for i, j in zip(log, after, strict=True)
            ]
        )
    assert max(err) < 1.0e-10
    return {"errors": err, "changed": diff}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
