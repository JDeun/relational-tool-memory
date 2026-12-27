"""DRAGONFLY. Encode controlled evidence in Dory's existing delta-rule kernels."""

import json
import math

import rtm_repair_memodaydory_model as d
import torch

DT = torch.float64
H = torch.tensor([1 / 256, 1 / 32, 3 / 32, 3 / 8], dtype=DT)
A = 0.2
EPS = 1e-6
DECAY = 0.995


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def evidence(seed, n, length, kappa=0.5):
    rng = torch.Generator().manual_seed(seed)

    def toss(*shape):
        return torch.rand(shape, dtype=DT, generator=rng)

    start = 2 * (toss(n) < 0.5).to(DT) - 1
    rate = H[torch.arange(n) % len(H)]
    flip = 1 - 2 * (toss(n, length) < rate[:, None]).to(DT)
    group = start[:, None] * flip.cumprod(1)
    # Symmetric sign observation with a separate no-information outcome.
    sign = group * (2 * (toss(n, length) < (1 + kappa) / 2).to(DT) - 1)
    return kappa * sign * (toss(n, length) < 0.625)


def parameters(b, rates=H):
    if b.ndim != 2 or rates.shape != (4,):
        raise ValueError("batch by time and four heads")
    n, length = b.shape
    k = b.new_zeros(n, length + 1, 3, 2, 3)
    v = b.new_zeros(n, length + 1, 3, 4, 2)
    beta = b.new_full((n, length + 1, 3, 4), 0.5)
    decay = b.new_full((n, length + 1, 4), math.log(DECAY))
    k[:, 0, 0, :, 0] = A
    v[:, 0, 0, :, 0] = 0.5 * math.sqrt(A * A + EPS) / A
    # After the initialization word, all values are exactly zero.
    k[:, 1:, 0, :, 0] = A * (b != 0).to(DT)[:, :, None]
    k[:, 1:, 0, :, 1] = -A * b.sign()[:, :, None]
    k[:, 1:, 1, :, 1] = A
    # Dory's unit() divides by sqrt(norm^2 + epsilon). Compensate in beta.
    z = 2 * b.abs() / (1 + b.abs()) * (1 + EPS / (2 * A * A))
    beta[:, 1:, 0, :] = torch.where(b == 0, 0.5, z)[:, :, None]
    beta[:, 1:, 1, :] = 2 * rates * (1 + EPS / (A * A))
    if not bool(((beta > 0) & (beta < 1)).all()):
        raise ValueError("gate out of range")
    return k, v, decay, beta


def direct(old, b, rates=H):
    pos = old[:, :, 0] * (1 + b[:, None])
    neg = old[:, :, 1] * (1 - b[:, None])
    return torch.stack(
        [(1 - rates) * pos + rates * neg, rates * pos + (1 - rates) * neg], -1
    )


def decode(raw):
    return raw / raw[..., 0].sum(-1)[..., None, None]


def moments(pair):
    return torch.stack([pair.sum(-1), pair[..., 0] - pair[..., 1]], -1)


def reference(b, rates=H):
    x = b.new_full((len(b), 4, 2), 0.125)
    rows = [moments(x)]
    for z in b.T:
        y = direct(x, z, rates)
        x = y / y.sum((1, 2), keepdim=True)
        rows.append(moments(x))
    return torch.stack(rows, 1)


def read(kernel, params):
    k, v, decay, beta = params
    values = []
    for j in range(2):
        q = torch.zeros_like(k[:, :, 0])
        q[..., j] = A
        raw = kernel(q, k, v, decay, beta)
        values.append(raw[..., 0] * math.sqrt(3 * (A * A + EPS)) / A)
    return torch.stack(values, -1)


def stats(x, y):
    errors = (x - y).abs()
    if not bool(torch.isfinite(errors).all()):
        raise ArithmeticError("nonfinite")
    return {
        "max": float(errors.max()),
        "above": int((errors.amax((-1, -2)) > 1e-8).sum()),
        "group": float((x[..., 1].sum(-1) - y[..., 1].sum(-1)).abs().max()),
    }


def audit():
    b = evidence(1895101, 128, 48)
    ref = reference(b)
    params = parameters(b)
    seq = read(d.recurrent, params)
    par = read(d.parallel, params)
    scale = torch.cat(
        (torch.ones((len(b), 1), dtype=DT), (DECAY / (1 + b.abs())).cumprod(1)), 1
    )
    expected = ref * scale[..., None, None]
    return {
        "events": b.numel(),
        "positions": ref.shape[0] * ref.shape[1],
        "rates": H.tolist(),
        "range": [float(params[-1].min()), float(params[-1].max())],
        "min_scale": float(scale.min()),
        "sequential": stats(decode(seq), ref),
        "parallel": stats(decode(par), ref),
        "kernels": stats(decode(seq), decode(par)),
        "before_rescaling": stats(seq, expected),
    }


if __name__ == "__main__":
    setup()
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
