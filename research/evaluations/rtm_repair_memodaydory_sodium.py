"""SODIUM. Learn direction first and calibrate a separate unsigned read on fresh draws."""

import json
from collections import Counter

import rtm_repair_memodaydory_lithium as l
import torch

SEEDS = (1712101, 1712102, 1712103)
RATES = (1, 3, 5, 7)
N = 65536


def packed(x):
    return x[:, 0].long() * 16 + (
        ((x[:, 1:5].long() + 1) // 2) @ torch.tensor([8, 4, 2, 1])
    )


def compress(rows, targets):
    grid = l.grid(RATES)
    lookup = torch.full((32,), -1)
    lookup[packed(grid[::8])] = torch.arange(24)
    ids = (lookup[packed(rows)] * 2 + rows[:, 5].long()) * 4 + rows[:, 6].long() // 2
    total = torch.bincount(ids, minlength=len(grid))
    signed = 2 * torch.bincount(ids[targets == 1], minlength=len(grid)) - total
    return total, signed


def draw(seed, stream, n=N):
    gen = torch.Generator().manual_seed(100 * seed + stream)
    a, b, c, d, k, x1, x2, y1, y2 = torch.rand(n, 9, dtype=l.DT, generator=gen).unbind(
        1
    )

    def sign(test):
        return 2 * test.long() - 1

    u = sign(a < 0.5)
    v = u * sign(b < 0.75)
    copy = c < 0.5
    q = d < 0.5
    r = 2 * (4 * k).long() + 1
    first = v * sign(y1 >= r / 16)
    second = torch.where(copy, first, v * sign(y2 >= 0.25))
    rows = torch.stack(
        (copy, u * sign(x1 >= 0.125), u * sign(x2 >= 0.25), first, second, q, r), 1
    )
    return compress(rows, torch.where(q, v, u))


def without_controls(rows):
    passive = rows.clone()
    passive[:, 3:5] = 0
    return passive


def initialize(seed, early, family):
    z = l.initial(seed, early)
    if family == "linear":
        return z[: l.dim(early) + 1].clone()
    if family in ("nonlinear", "output"):
        return torch.cat((z[:-9], torch.zeros(8, dtype=l.DT), z[-9:]))
    return z


def predict(tap, x, t, family="internal", kind="direct"):
    if family == "linear":
        return (x @ t[:-1] + t[-1]).tanh()
    if family in ("nonlinear", "output"):
        h = (x @ t[:-17].view(x.size(1), 8) + t[-17:-9]).tanh()
        if family == "output":
            h = h + l.g.emit(tap.net, 4, tap.x, tap.u, tap.r, tap.state, Counter())
        return (h @ t[-9:-1] + t[-1]).tanh()
    if family != "internal":
        raise ValueError("unknown read")
    return l.predict(tap, x, t, kind)


def mse(y, n, s):
    return (n * (1 + y.square()) - 2 * s * y).sum() / n.sum()


def fit(seed, family, tap, x, early, n, s):
    w = initialize(seed, early, family).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.025, foreach=False)
    for _ in range(256):
        opt.zero_grad(set_to_none=True)
        loss = mse(predict(tap, x, w, family), n, s)
        loss.backward()
        opt.step()
    w = w.detach()
    y = predict(tap, x, w, family)
    if not y.isfinite().all():
        raise ArithmeticError("nonfinite fit")
    return w.tolist(), float(mse(y, n, s)), torch.where(y >= 0, 1, -1)


def train(seed):
    taps = l.context(seed)
    rows = l.grid(RATES)
    n, s = draw(seed, 1)
    m, v = draw(seed, 2)
    weights = {}
    losses = {}
    for name in ("", "linear", "nonlinear", "output", "passive"):
        group = name or "internal"
        family = "internal" if group == "passive" else group
        data = without_controls(rows) if group == "passive" else rows
        late = name + "late"
        weights[late], losses[late], direction = fit(
            seed, family, taps[4], l.features(data, False), False, n, s
        )
        for site in (0, 2) if not name else (0,):
            key = name + "gate" + str(site)
            weights[key], losses[key], _ = fit(
                seed, family, taps[site], l.features(data, True), True, m, v * direction
            )
    return {
        "seed": seed,
        "weights": weights,
        "mse": losses,
        "draws": [[x.tolist() for x in pair] for pair in ((n, s), (m, v))],
    }


if __name__ == "__main__":
    l.g.f.u.setup()
    print(json.dumps([train(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
