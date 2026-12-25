"""Learn a readout-preserving turn and a matched output-only correction on toy histories."""

import numpy as np
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_tangent_rotate import rotate
from rtm_repair_memodaydory_tangent_suffix import forward

BASES = (981401, 981501)
RATES = (0.9, 0.5, 0.1)
SIZE = 1024
CHECKS = 16
STEPS = 32
LR = 0.05


def generator(seed):
    return np.random.Generator(np.random.PCG64(seed))


def sample(seed, n, rate, *, observed=True):
    """Each row group is one pair of outcomes. Test targets stay outside prediction."""
    if type(n) is not int or n <= 0 or not 0 <= rate <= 1:
        raise ValueError("Invalid synthetic environment")
    rng = generator(seed)
    first = rng.choice((-1.0, 1.0), n)
    cue = rng.choice((-1.0, 1.0), n)
    actual = cue * np.where(rng.random(n) < rate, 1.0, -1.0)
    outcomes = np.column_stack((first, first * actual))
    quality = rng.choice((-1.0, 1.0), (n, 2))
    signal = rng.standard_normal((n, 2)) + np.where(quality > 0, 0.9, 0.2) * outcomes
    x = np.stack((signal, np.repeat(cue[:, None], 2, axis=1), quality), axis=-1)
    x = np.concatenate((x, rng.standard_normal((n, 2, 5))), axis=-1)
    x = torch.from_numpy(x)
    return (x, torch.from_numpy(outcomes)) if observed else x


def basis(seed):
    return torch.from_numpy(
        np.linalg.qr(generator(seed).standard_normal((8, 8)))[0].copy()
    )


def augmented(x):
    return torch.cat((x, x.new_ones((*x.shape[:-1], 1))), dim=-1)


def ridge(x, y):
    rhs = x.T @ y
    return torch.linalg.solve(x.T @ x + torch.eye(x.shape[-1], dtype=x.dtype), rhs)


def states(h, *, serial=False):
    flat = h.reshape(-1, 8)
    future = forward(flat, serial=serial).reshape(*h.shape[:-1], 2, 8)
    return torch.cat((h.unsqueeze(-2), future), dim=-2)


def read(x, heads):
    return (augmented(F.normalize(x, dim=-1)) * heads).sum(-1)


def learn(h, y):
    if (
        h.shape != (len(y), 2, 8)
        or y.shape != (len(h), 2)
        or not ((y == 1) | (y == -1)).all()
    ):
        raise ValueError("Paired sign training data expected")
    x = F.normalize(states(h), dim=-1)
    heads = torch.stack(
        [ridge(augmented(x[:, :, i].reshape(-1, 8)), y.flatten()) for i in range(3)]
    )
    relation = ridge(augmented(x[:, :, 0].mean(1)), y.prod(1))
    return heads, relation


def evidence(h, heads, relation):
    x = F.normalize(h, dim=-1)
    o = augmented(x) @ heads[0]
    r = augmented(x.mean(1)) @ relation
    polarity = (o[:, 0] + r.sign() * o[:, 1]).sign()
    mask = (o.abs() < 0.25).all(-1) & (r.abs() >= 0.25) & (polarity != 0)
    a = polarity * r.abs().clamp_max(1) * mask
    return o, r, torch.stack((a, r.sign() * a), dim=1)


def turn(h, heads, vector, a):
    return rotate(h.reshape(-1, 8), heads[0], vector, a.flatten()).reshape_as(h)


def direct_features(h, raw, moved, a, heads):
    """The late correction may see its own current score, never a future sibling."""
    before = raw[..., 0:1]
    sign = a.sign().unsqueeze(-1)
    oriented = before * sign
    here = raw[..., 1:] * sign
    diff = F.normalize(moved - h, dim=-1)
    projection = (diff.unsqueeze(-2) * heads[1:, :-1]).sum(-1) * sign
    features = torch.stack(
        torch.broadcast_tensors(
            torch.ones_like(before),
            before.abs(),
            before.flip(1).abs(),
            oriented,
            oriented.flip(1),
            here,
            here.abs(),
            projection,
        ),
        dim=-1,
    )
    return a[..., None, None] * features


def minimize(initial, predict, y, steps):
    w = initial.clone().requires_grad_()
    opt = torch.optim.Adam([w], lr=LR, foreach=False)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = (predict(w) - y[..., None]).square().mean()
        loss.backward()
        if (
            not torch.isfinite(loss)
            or w.grad is None
            or not torch.isfinite(w.grad).all()
        ):
            raise ArithmeticError("Nonfinite objective or gradient")
        losses.append(loss.detach())
        opt.step()
    return w.detach(), torch.stack(losses)


def fit_writer(h, y, heads, relation, steps=STEPS):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Missing optimization budget")
    _, _, a = evidence(h, heads, relation)
    keep = (a != 0).all(1)
    if not keep.any():
        raise ValueError("No eligible pairs for the fixed protocol")
    h, y, a = h[keep], y[keep], a[keep]

    def internal(w):
        edited = turn(h, heads, w, a)
        return read(states(edited), heads)[..., 1:]

    start = torch.linspace(-1, 1, 8, dtype=h.dtype)
    vector, vloss = minimize(start, internal, y, steps)
    plain = read(states(h), heads)
    features = direct_features(h, plain, turn(h, heads, vector, a), a, heads)

    def external(w):
        return plain[..., 1:] + (features * w).sum(-1)

    coef, closs = minimize(torch.zeros_like(start), external, y, steps)
    return vector, coef, torch.stack((vloss, closs)), keep


def history(seed):
    q = basis(seed)
    x, y = sample(seed + 1, SIZE, RATES[0])
    heads, relation = learn(x @ q, y)
    x, y = sample(seed + 2, SIZE, RATES[0])
    vector, coef, loss, keep = fit_writer(x @ q, y, heads, relation)
    return {
        "q": q,
        "heads": heads,
        "relation": relation,
        "vector": vector,
        "coef": coef,
        "loss": loss,
        "train": keep,
    }
