"""GREBE. Write an inferred sensor relation before the next observation."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_titanium as t
import torch
from torch.nn import functional as F

g, DT = t.g, t.DT
SITES = (0, 2, 4)
SEEDS = range(1871101, 1871105)


class Events(NamedTuple):
    words: torch.Tensor
    label: torch.Tensor


def draw(seed, flip, n, first, delay=8):
    rng = torch.Generator().manual_seed(seed)

    def rand(w, *shape):
        return torch.randint(w, (n, *shape), generator=rng)

    order = rand(2)
    y = rand(2)
    preferred = order ^ flip
    accurate = rand(8, 2) < torch.where(torch.arange(2) == preferred[:, None], 7, 5)
    pair = y[:, None] ^ (~accurate).long()
    last = 12 + 2 * pair[:, 0] + pair[:, 1]
    words = torch.cat(
        (
            first + rand(4, 1),
            4 + torch.stack([1 - order, order], 1),
            6 + rand(6, delay),
            last[:, None],
        ),
        1,
    )
    return Events(words, y.to(DT))


def pair(words):
    code = words[:, -1] - 12
    return torch.stack([code // 2, code % 2], 1).to(DT) * 2 - 1


def infer(train):
    hit = pair(train.words) == (train.label[:, None] * 2 - 1)
    return torch.stack([hit[train.words[:, 2] == i].sum(0) for i in (4, 5)])


def relation(words, stats):
    return 1 - 2 * stats.argmax(1)[words[:, 2] - 4].to(DT)


def follow(reports, sign):
    return torch.where(sign > 0, reports[:, 0], reports[:, 1])


def step(net, site, prev, x):
    c = Counter()
    nxt, u, r = g.project(net, prev, x, c)
    return nxt, g.emit(net, site, x, u, r, nxt.state, c)


def initial(stack, n):
    return tuple(t.expand(v, n) for v in stack.prev)


def roll(stack, prev, words):
    for token in words.T:
        x = stack.ctx.net.w["model.embed_tokens.weight"][token]
        saved = []
        for net, h, p in zip(stack.nets, SITES, prev, strict=True):
            now, x = step(net, h, p, x)
            saved.append(now)
        prev = tuple(saved)
    return prev


class Frame(NamedTuple):
    prev: tuple
    x: torch.Tensor
    sign: torch.Tensor
    reports: torch.Tensor


def frame(stack, words, stats):
    prev = roll(stack, initial(stack, len(words)), words[:, :-1])
    return Frame(
        prev,
        stack.ctx.net.w["model.embed_tokens.weight"][words[:, -1]],
        relation(words, stats),
        pair(words),
    )


def pick(a, i):
    return Frame(
        tuple(g.cache.Cache(p.tail[i], p.state[i]) for p in a.prev),
        a.x[i],
        a.sign[i],
        a.reports[i],
    )


def signal(stack, a, site, delta, direct=False):
    x = a.x
    for net, h, p in zip(stack.nets, SITES, a.prev, strict=True):
        if direct:
            mem = g.q.resolve(stack.ctx._replace(second=net, previous=p), x)
            raw = mem.offset + (mem.direction[..., None] * p.state).sum(-2)
            if h == site:
                raw = raw + (mem.direction[..., None] * delta).sum(-2)
            x = g.post(net, h, x, mem.gate, raw, Counter())
        else:
            if h == site:
                p = p._replace(state=p.state + delta)
            _, x = step(net, h, p, x)
    return x


def delta(sign, weight):
    return sign[:, None, None, None] * weight


def train(stack, a, y, site, seed, steps=128):
    rng = torch.Generator().manual_seed(seed)
    w = torch.zeros(4, 3, 2, dtype=DT, requires_grad=True)
    head = torch.zeros(9, dtype=DT, requires_grad=True)
    opt = torch.optim.Adam([w, head], lr=0.035)
    for _ in range(steps):
        i = torch.randint(len(y), (128,), generator=rng)
        batch = pick(a, i)
        h = signal(stack, batch, site, delta(batch.sign, w))
        loss = F.binary_cross_entropy_with_logits(h @ head[:8] + head[8], y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return w.detach(), head.detach()


def score(h, head):
    return h @ head[:8] + head[8]


def linear(a, joint):
    parts = [a.reports, a.sign[:, None], torch.ones_like(a.sign[:, None])]
    if joint:
        parts.append(a.reports * a.sign[:, None])
    return torch.cat(parts, 1)


def ridge(x, y):
    return torch.linalg.solve(
        x.T @ x + 0.001 * torch.eye(x.size(1), dtype=DT), x.T @ (2 * y - 1)
    )


def fit(stack, data, valid, seed):
    stats = infer(data)
    a = frame(stack, data.words, stats)
    b = frame(stack, valid.words, stats)
    fits = {site: train(stack, a, data.label, site, seed) for site in (*SITES, None)}
    hits = {
        site: int(
            (
                (score(signal(stack, b, site, delta(b.sign, w)), r) > 0) == valid.label
            ).sum()
        )
        for site, (w, r) in fits.items()
        if site is not None
    }
    chosen = max(hits, key=hits.get)
    return (
        stats,
        fits,
        hits,
        chosen,
        [ridge(linear(a, v), data.label) for v in (False, True)],
    )


def predictions(stack, fit, words):
    stats, fits, _, site, heads = fit
    a = frame(stack, words, stats)
    w, r = fits[site]
    clean = signal(stack, a, None, None)
    out = {
        f"site{i}": score(signal(stack, a, i, delta(a.sign, p)), q)
        for i, (p, q) in fits.items()
        if i is not None
    }
    out.update(
        {
            "write": out[f"site{site}"],
            "base": score(clean, fits[None][1]),
            "removed": score(clean, r),
            "reverse": score(signal(stack, a, site, -delta(a.sign, w)), r),
            "expanded": score(signal(stack, a, site, delta(a.sign, w), True), r),
            "add": linear(a, False) @ heads[0],
            "product": linear(a, True) @ heads[1],
            "preferred": follow(a.reports, a.sign),
        }
    )
    if not all(torch.isfinite(x).all() for x in out.values()):
        raise ArithmeticError("nonfinite")
    return out


def metrics(pred, data):
    y = data.label
    reports = pair(data.words)
    order = data.words[:, 2] == 4
    agree = reports[:, 0] == reports[:, 1]
    best = (pred["write"] > 0) == y
    out = {}
    for k, v in pred.items():
        h = (v > 0) == y
        out[k] = {
            "hits": int(h.sum()),
            "order0": int((h & order).sum()),
            "order1": int((h & ~order).sum()),
            "agree": int((h & agree).sum()),
            "disagree": int((h & ~agree).sum()),
            "fixed": int((best & ~h).sum()),
            "lost": int((~best & h).sum()),
            "error": float((pred["write"] - v).abs().max()),
        }
    return {
        "metrics": out,
        "n": len(y),
        "agreement": int(agree.sum()),
        "order0": int(order.sum()),
    }


def summarize(rows):
    totals = {}
    for k in rows[0]["metrics"]:
        parts = [z["metrics"][k] for z in rows]
        gaps = [p["fixed"] - p["lost"] for p in parts]
        values = {key: sum(p[key] for p in parts) for key in parts[0] if key != "error"}
        values.update(
            error=max(p["error"] for p in parts),
            leave_model=sum(gaps) - max(gaps),
            leave_event=sum(gaps) - int(values["fixed"] > 0),
        )
        totals[k] = values
    return {
        "totals": totals,
        **{key: sum(a[key] for a in rows) for key in ("n", "agreement", "order0")},
    }


def run(seed):
    stack = t.make(seed)
    flip = int(
        torch.randint(2, (1,), generator=torch.Generator().manual_seed(10 * seed))
    )
    model = fit(
        stack,
        draw(seed + 10, flip, 1024, 16),
        draw(seed + 20, flip, 512, 20),
        seed + 30,
    )
    test = draw(seed + 40, flip, 1024, 24)
    pred = predictions(stack, model, test.words)
    return {
        "seed": seed,
        "flip": flip,
        "stats": model[0].tolist(),
        "valid": model[2],
        "chosen": model[3],
        **metrics(pred, test),
    }


if __name__ == "__main__":
    t.setup()
    rows = [run(i) for i in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": summarize(rows)}, sort_keys=True, allow_nan=False
        )
    )
