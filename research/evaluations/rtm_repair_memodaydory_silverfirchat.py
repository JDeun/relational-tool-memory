"""Value next-step relation distributions without seeing the tool response."""

import json

import rtm_repair_memodaydory_paleglenjay as r
import torch
from rtm_repair_memodaydory_pinegrovewren import info

TICKS = (5, 9, 13, 17, 21)

import numpy as np
import rtm_repair_memodaydory_springislewren as m
from rtm_repair_memodaydory_springislewren import (
    Endpoint,
    ReadOnly,
    a,
    clock,
    d,
    draw,
    g,
    q,
    query,
    x,
)

SEEDS = range(290301001, 290301009)


def edges(seed, k):
    return int(a.stream(seed, 118, k).integers(3, 14)), int(
        a.stream(seed, 119, k).integers(14, 23)
    )


def release(seed, k, pattern, interrupt, truth, shared):
    block = 4
    turn, latest = edges(shared, k)
    first = a.stream(seed, 107, k).permutation(6)
    second = np.array([0, 1, 3, 2, 4, 5])[first]
    links = first
    cut = int(a.stream(shared, 126, k).integers(2, 24))
    gap = int(a.stream(shared, 127, k).integers(4, 13))
    rng = a.stream(shared, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = (
                first if pattern == "return" else np.array([0, 1, 4, 3, 2, 5])[first]
            )
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = clock.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        if truth:
            group = np.empty(6, dtype=int)
            group[links] = np.repeat(np.arange(2), 3)
            for index in (0, 2):
                cell = options[index].cell
                flag = int(masked[index] and group[w] == group[cell])
                keys[cell] = (keys[cell][0], mode ^ flag)
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut:
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else (0.06, 0.78)[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if interrupt and gap <= n + 1 < gap + 9 else prob):
            mode ^= 1


TAGS = ("memory", "exchange_history", "collapse", "current", "instant", "greedy")


def alternatives(s):
    return np.stack([s, s[[3, 1, 2, 0]], m.expand(m.marginal(s)) / 4])


def transport(states, pre, masks, pair, agree, coef):
    def obs(i, y):
        ev = pre[2][:, i, y].sum(2)
        return m.expand(np.stack([ev, q.swap(ev, masks[i])]))

    raw = np.stack([obs(i, y) for i in pair for y in (0, 1)])
    n = len(states)
    batch = np.repeat(states, 4, axis=0)
    events = np.tile(raw, (n, 1, 1, 1, 1))
    z, w, rates = m.update(
        torch.from_numpy(batch),
        torch.from_numpy(events),
        torch.full((n * 4,), agree, dtype=torch.float64),
        coef,
    )
    weights = w.numpy().reshape(n, 2, 2)
    after = z.numpy().reshape(n, 2, 2, 4, 2, 10, 2)
    prior = (batch * events / w.numpy()[:, None, None, None, None]).reshape(after.shape)
    assert abs(weights.sum(2) - 1).max() < 1e-10 and weights.min() > 0
    assert (
        np.ptp(weights, axis=0).max() < 1e-10
        and np.ptp(rates.numpy().reshape(n, 2, 2, 3), axis=0).max() < 1e-10
    )

    def fold(t):
        return np.stack([m.marginal(x) for x in t.reshape(-1, 4, 2, 10, 2)]).reshape(
            n, 2, 2, 2, 10, 2
        )

    now = fold(prior)
    assert np.ptp(now, axis=0).max() < 1e-10
    return weights, now, fold(after)


def value(w, g):
    z = g.reshape(*w.shape, -1)
    diff = z[:, :, 0] - z[:, :, 1]
    return w.prod(2) * np.square(diff).sum(2)


def diagnostics(s, pre, masks, pair, agree, coef):
    states = alternatives(s)
    assert max(abs(m.marginal(v) - m.marginal(s)).max() for v in states) < 1e-10
    w, now, future = transport(states, pre, masks, pair, agree, coef)
    group = future.sum((3, 5))
    gains = value(w, group)
    current = value(w, now.sum((3, 5)))[0]
    original = np.array([info.value(info.partition(s, pre, masks, i)) for i in pair])
    assert abs(current - original).max() < 1e-10
    choices = np.vstack((gains, current))
    gaps = choices[:, 1] - choices[:, 0]
    delta = np.max(abs(group[1:] - group[0]), axis=(1, 2, 3))
    return choices, {"gap": gaps.tolist(), "delta": delta.tolist()}


class Probe:
    def __init__(self, tag, coef):
        self.tag, self.coef = tag, coef
        self.log = []

    def __call__(self, s, pre, masks, p, bits, signs):
        tick = len(signs) + 1
        if tick not in TICKS or self.tag == "greedy":
            return x.select(p)
        pair = (bits[:2].index(bits[2]), 2)
        if self.tag == "instant":
            return pair[info.first(p.sum(0).max(2).sum(1)[list(pair)])]
        scores, details = diagnostics(
            s, pre, masks, pair, d.match([*signs, bits[2]]), self.coef
        )
        self.log.append(details)
        return pair[info.first(scores[TAGS.index(self.tag)])]


def evaluate(seed, k, kind, interrupt, coef, rules):
    def stream():
        return release(seed, k, kind, interrupt, x.truth(seed, k), seed)

    return {
        tag: m.live(stream(), k % 2, coef, tag, rule) for tag, rule in rules.items()
    }


def run(seed, k, kind, interrupt, coef):
    rules = {tag: Probe(tag, coef) for tag in TAGS}
    paths = evaluate(seed, k, kind, interrupt, coef, rules)
    result = r.report(paths, seed, k, kind, interrupt, seed, coef)
    result["probe"] = rules["memory"].log
    return result


def batch(seed, i, coef):
    return [
        run(seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, coef) for k in range(8)
    ]


def study(seeds):
    models = m.fit(seeds[0] + 50000)
    reports = [batch(seed, i, models[1]) for i, seed in enumerate(seeds)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
