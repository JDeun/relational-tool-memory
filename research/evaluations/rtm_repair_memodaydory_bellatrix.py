"""BELLATRIX. Discover a single corrective memory for two different horizons."""

import json

import rtm_repair_memodaydory_lyra as y
import torch
from rtm_repair_memodaydory_lyra import g, m, u

SEEDS = (1664101, 1664102, 1664103)
HORIZONS = ("now", "next")
DIMS = {"matrix": 33, "output": 42, "nonlinear": 50, "linear": 8}


def sample(seed, size=32768):
    rng = torch.Generator().manual_seed(seed * 100 + 3)

    def noise(width):
        return torch.rand(size, width, generator=rng, dtype=u.DT)

    h = 0.125 + 0.75 * (noise(1) < 0.5).double()
    initial = noise(1) < 0.5
    flips = noise(8) < h
    states = torch.cat((initial, flips), 1).long().cumsum(1) % 2
    chance = 0.74 + 0.24 * states.double()
    history = noise(8) < chance[:, :8]
    ids = history.long() @ (2 ** torch.arange(7, -1, -1))
    counts = torch.bincount(ids, minlength=256)
    hits = [
        torch.zeros_like(counts).scatter_add_(
            0, ids, (noise(8) < chance[:, j, None]).sum(1)
        )
        for j in (7, 8)
    ]
    return counts, hits


def select(rows, sizes, pairs, valid, jobs):
    scores = sum((pairs[j].double().square() / sizes.clamp_min(1)).sum(1) for j in jobs)
    keep = valid & (scores >= scores[valid].max() - 2 * m.MARGIN)
    ids = keep.nonzero().flatten().tolist()

    def exact(i):
        return sum(m.exact_score(sizes[i].tolist(), pairs[j][i].tolist()) for j in jobs)

    return rows[max(ids, key=exact)]


def choose(data, freq, hits):
    rows, ids, raw, signs = data
    sizes = m.buckets(freq, ids, signs)
    pairs = [m.buckets(hit, ids, signs) for hit in hits]
    all_ok = torch.ones_like(raw)
    result = {}
    for key, allow, jobs in (
        ("shared", all_ok, (0, 1)),
        ("subset", raw, (0, 1)),
        ("now", all_ok, (0,)),
        ("next", all_ok, (1,)),
    ):
        masks = select(rows, sizes, pairs, allow, jobs)
        result[key] = [m.summarize(freq, h, masks) for h in hits]
    return result


def head(h, t):
    return (h @ t[-18:-2].view(8, 2) + t[-2:]).sigmoid()


def decode(ctx, state, t, literal=False):
    net, mem = ctx
    if literal:
        h = g.cache.finish(net, g.cache.Cache(mem.previous.tail, state), mem.slot)
        out = net.layer(h[:, None], 1)[:, 0]
    else:
        raw = mem.offset + (state * mem.direction[..., None]).sum(-2)
        out = g.end(net, mem, raw)
    return head(out, t)


def predict(ctx, x, t, key):
    net, mem = ctx
    if key == "linear":
        return (x @ t[:6].view(3, 2) + t[6:8]).sigmoid()
    if key == "nonlinear":
        return head((x @ t[:24].view(3, 8) + t[24:32]).tanh(), t)
    if key in ("output", "exact"):
        raw = mem.offset + (mem.previous.state * mem.direction[..., None]).sum(-2)
        if key == "exact":
            coef = (mem.direction[:, :3] * t[:9].view(3, 3)).sum(-1) * x
            raw = torch.cat(
                (raw[:, :3] + coef[..., None] * t[9:15].view(3, 2), raw[:, 3:]), dim=1
            )
        out = g.end(net, mem, raw)
        if key == "output":
            out = out + (x @ t[:24].view(3, 8)).tanh()
        return head(out, t)
    signal = {"matrix": x, "literal": x, "remove": x * 0, "reverse": -x}[key]
    return decode(ctx, y.write(mem, signal, t), t, key == "literal")


def fit(ctx, x, seed, key, target, mass):
    rng = torch.Generator().manual_seed(seed * 100 + 7)
    t = (0.25 * torch.randn(DIMS[key], generator=rng, dtype=u.DT)).requires_grad_()
    opt = torch.optim.Adam([t], lr=0.025, foreach=False)
    for _ in range(192):
        opt.zero_grad(set_to_none=True)
        err = 0.74 + 0.24 * predict(ctx, x, t, key) - target
        loss = mass @ err.square().mean(1)
        loss.backward()
        opt.step()
    g.require(bool(t.isfinite().all()), "fit")
    return t.detach().tolist()


def train(data, seed):
    freq, hits = sample(seed)
    summaries = choose(data, freq, hits)
    (a, w), (b, v) = map(y.target, summaries["shared"])
    g.require(torch.equal(w, v), "mismatched histories")
    x = y.signs(torch.arange(8))
    ctx = u.context(seed, x)
    targets = torch.stack((a, b), 1)
    return {
        "seed": seed,
        "n": int(freq.sum()),
        "summaries": summaries,
        "weights": {k: fit(ctx, x, seed, k, targets, w) for k in DIMS},
    }


if __name__ == "__main__":
    u.setup()
    data = m.design()
    print(json.dumps([train(data, s) for s in SEEDS], sort_keys=True, allow_nan=False))
