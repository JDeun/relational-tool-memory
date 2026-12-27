"""ROCKWREN. Cache a group only if the sign still depends on it."""

import json

import rtm_repair_memodaydory_rosella as r
import torch
from rtm_repair_memodaydory_rosella import c, w
from torch.nn import functional as F

g = c.g
SEEDS = range(10101301, 10101313)


def first(net, x, group, expanded):
    # The next convolution still needs the unactivated first q projection.
    ix = g.rows((group,), 3)
    u = net.norm(x) * net.w["model.layers.0.norm.weight"]

    def linear(tag):
        return F.linear(u, net.w[g.P + tag + "_proj.weight"][ix[tag]])

    packed = torch.cat([linear(t) for t in "vkq"], -1)
    cols = ix["v"] + [24 + i for i in ix["k"]] + [42 + i for i in ix["q"]]
    n = len(x)
    cached = x.new_zeros(n, 48)
    cached[:, cols] = packed
    raw = F.silu(packed[:, :21] * net.w[g.P + "conv1d.weight"][cols[:21], 0, -1])
    k = g.unit(raw[:, 12:].reshape(n, 3, 1, 3))
    v = raw[:, :12].reshape(n, 3, 2, 2)
    beta = linear("b").sigmoid().reshape(n, 3, 2)
    if expanded:
        terms = []
        for j in range(3):
            key = k[:, j]
            pred = x.new_zeros(n, 2, 2)
            for prev, delta in terms:
                pred += (key * prev).sum(-1)[..., None] * delta
            terms.append((key, beta[:, j, :, None] * (v[:, j] - pred)))
        return cached, terms
    state = x.new_zeros(n, 2, 3, 2)
    for j in range(3):
        key = k[:, j, ..., None]
        delta = (v[:, j] - (key * state).sum(-2)) * beta[:, j, :, None]
        state += key * delta.unsqueeze(-2)
    return cached, state


def encode(raw, u, means):
    return raw + (means.atanh() / 1.25 - g.dot(raw, u))[:, :, None] * u


def partial(net, x, group, expanded):
    backend = g.expansion if expanded else g.mat_step
    carry = first(net, x[:, 0], group, expanded)
    return g.step(net, x[:, 1], backend, group + 2, carry)[0] - x[:, 1]


def radii(net, terms, u):
    theta = terms.ridge[:-1]
    t = theta - (theta @ u) * u
    proj = t @ net.w[g.P + "out_proj.weight"] * net.w[g.P + "norm.weight"]
    return 2 * proj.reshape(2, 4).norm(dim=1)


def early(net, u, terms, data, plan, reading, buy, expanded):
    d, src = reading.score, reading.source
    lo, hi = r.interval(net, u, terms, data.x[:, 1], d, src)
    need = buy & (lo <= 0) & (hi >= 0)
    guess = d > 0
    guess[buy] = lo[buy] > 0
    radii_by_group = radii(net, terms, u)
    a, b = radii_by_group.argsort(descending=True, stable=True).tolist()
    path = torch.zeros_like(buy, dtype=torch.long)
    used = torch.zeros_like(path)
    fallback = 0
    if need.any():
        active = torch.where(need)[0]
        pre = c.read(r.take(plan, need), torch.zeros_like(active))
        x = encode(data.x[need], u, pre.means)
        second = x[:, 1] + partial(net, x, a, expanded)
        h = second + (2 * d[need] + src[need] - g.dot(second, u))[:, None] * u
        base = w.scalar(terms, h, d[need])
        radius = radii_by_group[b]
        pad = 1e-10 * (1 + terms.rounding_scale + base.abs() + radius)
        lower = base + terms.lower[0] - radius - pad
        upper = base + terms.upper[0] + radius + pad
        path[active] = 1
        guess[active] = lower > 0
        again = (lower <= 0) & (upper >= 0)
        if again.any():
            remaining = active[again]
            delta = partial(net, x[again], b, expanded)
            final = h[again] + delta - g.dot(delta, u)[:, None] * u
            path[remaining] = 2
            guess[remaining], used[remaining], fallback = w.selective(
                net, terms, final, d[remaining]
            )
    return guess, path, used, fallback


def diff(before, after, truth, mask):
    out = c.w.b.contrast(before, after, truth.y, mask)
    for key, x in (
        ("pairs_before", before),
        ("pairs_after", torch.where(mask, after, before)),
    ):
        out[key] = int((x == truth.y).reshape(-1, 2).all(1).sum())
    return out


def evaluate(net, frame, table, weights, tight, ep, truth):
    plan = c.decision(ep.data, frame, table, c.adapt(ep))
    buy = plan.gain > c.PRICE
    reply = ep.ask(buy)
    reading = c.read(plan, reply)
    args = (net, frame.shared, tight, ep.data, plan, reading, buy)
    guess, path, used, backup = early(*args, False)
    alt = early(*args, True)
    assert (
        all(
            torch.equal(a, b) for a, b in zip((guess, path, used), alt[:3], strict=True)
        )
        and backup == alt[3]
    )
    state = c.prefix(net, frame, ep.data, plan)

    def arm(h, key="write"):
        return c.apply(net, frame, h, plan, weights, reply, key)

    dense = arm(state)
    independent = arm(c.prefix(net, frame, ep.data, plan, g.expansion))
    error = (dense.score - independent.score).abs().max().item()
    assert (
        error < 1e-9
        and torch.equal(guess, dense.score > 0)
        and torch.equal(guess, independent.score > 0)
    )
    flips = c.replay(
        net, frame, ep, table, weights, state, dense, lambda p, h: p.gain > c.PRICE
    )
    x = encode(ep.data.x, frame.shared, c.read(plan, torch.zeros_like(reply)).means)
    second = g.step(net, x[:, 1], g.mat_step, 4)[0]
    baseline = reading.score > 0
    variants = {
        "raw": arm(state._replace(second=ep.data.x[:, 1])).score > 0,
        "single": arm(state._replace(second=second)).score > 0,
        "direct": baseline,
        "reverse": arm(state, "reverse").score > 0,
        "removed": arm(state, "removed").score > 0,
    }
    regions = {
        "all": torch.ones_like(buy),
        "skip": buy & (path == 0),
        "first": path == 1,
        "both": path == 2,
        "inside": path > 0,
    }
    groups = int(path.sum())
    return {
        "n": len(buy),
        "paid": int(buy.sum()),
        "active": int((path > 0).sum()),
        "groups": groups,
        "projection_dots": (30 + 36 + 8) * groups,
        "mlp": int(used.sum()) + 13 * backup,
        "fallback": backup,
        "max_error": error,
        "replay_changes": flips,
        "contrast": {
            key: {v: diff(y, guess, truth, mask) for v, y in variants.items()}
            for key, mask in regions.items()
        },
    }


def study():
    rows = {label: [] for label in c.LABELS}
    for seed in SEEDS:
        axes, frame, table, _ = c.w.train(seed, 35)
        net, weights = c.train(seed, axes, frame, table)
        terms = r.spectral(w.prepare(net, weights["write"]))
        for j, label in enumerate(c.LABELS):
            ep, truth = c.episode(seed, j, axes, frame, table, False, 256)
            rows[label].append(evaluate(net, frame, table, weights, terms, ep, truth))
    by_law = {k: c.aggregate(v) for k, v in rows.items()}
    raw = c.aggregate(list(by_law.values()))
    return {
        "by_law": by_law,
        "raw": raw,
        "seeds": list(SEEDS),
        "restored": True,
        "passed": raw["groups"] < 2 * raw["active"],
        "exact_tie": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
