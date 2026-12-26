"""LITHIUM. Route using only agreement features at an earlier Dory read."""

import json
from collections import Counter
from itertools import combinations, product
from typing import NamedTuple

import rtm_repair_memodaydory_granite as g
import torch

DT = g.f.u.DT
SITES = (0, 2, 4)
SEEDS = (1711101, 1711102, 1711103)


def histories():
    return tuple(
        (d, *s)
        for d in (0, 1)
        for s in product((-1, 1), repeat=4)
        if not d or s[2] == s[3]
    )


def grid(rates=(2, 4, 6)):
    return torch.tensor(
        [(*h, q, k) for h, q, k in product(histories(), (0, 1), rates)], dtype=DT
    )


def features(rows, early, blind=False):
    """Compute the requested branch only. The last sign has weight zero on copies."""
    d, s, q, r = rows[:, :1], rows[:, 1:5], rows[:, 5:6], rows[:, 6:7]
    if blind:
        d = torch.zeros_like(d)
    x = torch.cat([s[:, :3], s[:, 3:] * (1 - d)], 1)
    if early:
        pairs = torch.stack(
            [x[:, i] * x[:, j] for i, j in combinations(range(4), 2)], 1
        )
        x = torch.cat([torch.ones_like(d), d, pairs], 1)
    z = torch.cat([x, x * (1 - r / 8)], 1)
    return torch.cat([z * (1 - q), z * q], 1)


def dim(early):
    return 32 if early else 16


def initial(seed, early):
    rng = torch.Generator().manual_seed(seed * 100 + 21 + int(early))

    def rand(n):
        return torch.randn(n, dtype=DT, generator=rng)

    return torch.cat([0.025 * rand(dim(early) * 8), 0.25 * rand(9)])


class Tap(NamedTuple):
    net: object
    x: torch.Tensor
    u: torch.Tensor
    r: torch.Tensor
    state: torch.Tensor


def read(tap, x, t, kind, counts, idx=None):
    """Only clean outputs feed the next state. Read just through the output projection."""
    net, *fields = tap
    slot, u, r, state = (
        [v.expand(len(x), *v.shape[1:]) for v in fields]
        if idx is None
        else [v[idx] for v in fields]
    )
    delta = (x @ t[:-9].view(x.size(1), 8)).view(-1, 4, 2)
    counts["effect_macs"] += x.numel() * 8
    out = g.emit(net, 4, slot, u, r, state, counts, delta, kind)
    return out @ t[-9:-1] + t[-1]


def context(seed):
    """Training can share the constant, clean backbone. No data-dependent read cached."""
    a = g.prepare(seed, 1)
    x = a.word
    taps = {}
    c = Counter()
    for h, net, prev in zip(SITES, a.nets, a.prev, strict=True):
        saved, u, r = g.project(net, prev, x, c)
        taps[h] = Tap(net, x, u, r, saved.state)
        if h != 4:
            x = g.emit(net, h, x, u, r, saved.state, c)
    return taps


def predict(tap, x, t, kind="direct"):
    return read(tap, x, t, kind, Counter()).tanh()


class Run(NamedTuple):
    first: torch.Tensor
    selected: torch.Tensor
    last: torch.Tensor
    stored: tuple
    costs: dict


def run(a, rows, site, gate, late, choose, kind="matrix", blind=False):
    if site not in SITES[:2] or len(a.word) != len(rows):
        raise ValueError("invalid tap")
    counts = Counter(
        {k: 0 for k in ("temporary_elements", "early", "late", "effect_macs")}
    )
    x = a.word
    stored = []
    for h, net, prev in zip(SITES, a.nets, a.prev, strict=True):
        saved, u, r = g.project(net, prev, x, counts)
        stored.append(saved)
        tap = Tap(net, x, u, r, saved.state)
        if h == site:
            counts["early"] += len(rows)
            first = read(tap, features(rows, True, blind), gate, kind, counts).tanh()
            mask = choose(first)
            if mask.shape != (len(rows),) or mask.dtype != torch.bool:
                raise ValueError("invalid mask")
        if h != 4:
            x = g.emit(net, h, x, u, r, saved.state, counts)
        else:
            idx = mask.nonzero().flatten()
            last = torch.zeros_like(first)
            if idx.numel():
                counts["late"] += len(idx)
                y = read(
                    tap, features(rows[idx], False, blind), late, kind, counts, idx
                )
                last = last.index_copy(0, idx, y.tanh())
    counts["stored_elements"] = sum(v.numel() for pair in stored for v in pair)
    return Run(first, mask, last, tuple(stored), dict(counts))


@torch.no_grad()
def audit(seed):
    rows = grid()
    a = g.prepare(seed, len(rows))
    ids = torch.arange(len(rows))
    plain = g.run(a, 4, ids < 0, None)
    cache = context(seed)
    gate = initial(seed, True)
    late = initial(seed, False)
    expected = predict(cache[4], features(rows, False), late)
    result = []
    for site in (0, 2):
        baseline = predict(cache[site], features(rows, True), gate)
        for name, mask in (
            ("none", ids < 0),
            ("quarter", ids % 4 == 0),
            ("all", ids >= 0),
        ):

            def choose(_, mask=mask):
                return mask

            actual = run(a, rows, site, gate, late, choose)
            direct = run(a, rows, site, gate, late, choose, "direct")
            err = {
                "clean": max(
                    g.cache_error(out.stored, plain.stored) for out in (actual, direct)
                ),
                "early": float((actual.first - baseline).abs().max()),
                "late": float((actual.last - expected * mask).abs().max()),
                "direct": max(
                    float((actual[j] - direct[j]).abs().max()) for j in (0, 2)
                ),
                "unselected": float((actual.last * ~mask).abs().max()),
            }
            bits = int(((actual.last >= 0) != (direct.last >= 0)).sum())
            if max(err.values()) > g.s.TOL or bits:
                raise ArithmeticError("read error")
            result.append(
                {
                    "site": site,
                    "group": name,
                    "selected": int(mask.sum()),
                    "errors": err,
                    "bits": bits,
                    "matrix": actual.costs,
                    "direct": direct.costs,
                }
            )
    return {"seed": seed, "rows": len(rows), "cases": result}


if __name__ == "__main__":
    g.f.u.setup()
    print(json.dumps([audit(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
