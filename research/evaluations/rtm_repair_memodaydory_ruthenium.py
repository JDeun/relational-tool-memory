"""RUTHENIUM. Train one shared write and four disjoint pre-question writes."""

import json
from collections import Counter

import rtm_repair_memodaydory_calcium as c
import torch

t, m = c.t, c.m
g = t.g
DT = t.DT
SEEDS = (1723101, 1723102, 1723103)
KEYS = ("site0", "site4", "split", "linear", "nonlinear", "output", "ols")


def sample(seed, n=c.N):
    rng = torch.Generator().manual_seed(100 * seed + 3)

    def draw(k, p):
        return 2 * (torch.rand(n, k, generator=rng, dtype=DT) < p).long() - 1

    a, b, w = draw(3, 0.5).unbind(1)
    align = torch.cat(
        [
            a[:, None] * draw(3, 4 / 5),
            b[:, None] * draw(3, 7 / 10),
            torch.ones(n, 3, dtype=torch.long),
        ],
        1,
    )
    u = draw(9, 0.5)
    first = u * draw(9, 7 / 8)
    second = u * align * w[:, None] * draw(9, 11 / 12)
    return c.collapse(
        (first * second).reshape(n, 3, 3).sum(2), torch.stack([a, b, a * b, w], 1)
    )


def inputs(totals, filled):
    if filled:
        totals = torch.where(totals == 0, torch.ones_like(totals), totals)
    return m.features(totals)


def writes(x, w):
    terms = x[:, [4, 5, 3, 2]]
    return terms[:, :, None, None, None] * w[:96].view(4, 4, 3, 2)


def routed(stack, delta, direct=False):
    n = len(delta)
    state = delta.flatten(0, 1)
    x = stack.ctx.net.w["model.embed_tokens.weight"][list(t.TOKENS)].repeat(n, 1)
    counts = Counter()
    for site, net, prev in zip(t.SITES, stack.nets, stack.prev, strict=True):
        prior = t.expand(prev, len(x))
        if direct:
            ctx = stack.ctx._replace(second=net, previous=prior)
            mem = g.q.resolve(ctx, x)
            raw = mem.offset + (mem.direction[..., None] * prev.state).sum(-2)
            if site == 0:
                raw = raw + (mem.direction[..., None] * state).sum(-2)
            x = g.post(net, site, x, mem.gate, raw, counts)
        else:
            if site == 0:
                prior = prior._replace(state=prior.state + state)
            saved, u, r = g.project(net, prior, x, counts)
            x = g.emit(net, site, x, u, r, saved.state, counts)
    return x.reshape(n, 4, 8)


def infer(stack, key, totals, w, filled=False, direct=False):
    x = inputs(totals, filled)
    if key == "split":
        return c.head(routed(stack, writes(x, w), direct), w)
    if key.startswith("site"):
        return c.head(t.read(stack, c.matrix(x, w), int(key[-1]), direct), w)
    return c.predict(stack, t.baseline(stack), x, w, key)


def train(seed):
    stack = t.make(seed)
    base = t.baseline(stack)
    n, v = sample(seed)
    x = m.features(c.GRID)
    weights = {}
    losses = {}
    for key in KEYS:

        def forecast(w, key=key):
            if key == "split":
                return c.head(routed(stack, writes(x, w)), w)
            return c.predict(stack, base, x, w, key)

        if key == "ols":
            w = c.least_squares(x, n, v)
        else:
            initial = c.initialize(seed, "site0" if key == "split" else key)
            if key == "split":
                initial = torch.cat([initial[:96], initial[-9:]])
            w = initial.requires_grad_()
            opt = torch.optim.Adam([w], lr=0.025, foreach=False)
            for _ in range(320):
                opt.zero_grad(set_to_none=True)
                err = c.mse(forecast(w), n, v)
                err.backward()
                opt.step()
            w = w.detach()
        weights[key] = w.tolist()
        losses[key] = float(c.mse(forecast(w), n, v))
    return {
        "seed": seed,
        "counts": n.tolist(),
        "sums": v.tolist(),
        "weights": weights,
        "loss": losses,
    }


if __name__ == "__main__":
    t.setup()
    print(json.dumps([train(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
