"""Remove the predictive shortcut between the two hidden calendar groups."""

import json

import numpy as np
import rtm_repair_memodaydory_oaktarnlark as d
import torch
from rtm_repair_memodaydory_meadowbriarauk import Endpoint, ReadOnly, g, query, r, t, z
from rtm_repair_memodaydory_oaktarnlark import a, b, c, l, m

SEEDS = range(266901001, 266901005)


def draw(rng, flag, links):
    old = rng.integers(2, size=6)
    changes = np.zeros(6, int)
    if rng.random() < 0.05:
        changes[int(rng.integers(6))] = 1
    else:
        groups = rng.random(2) < (0.5 if flag else 0.2)
        changes[links] = np.repeat(groups, 3)
    return old, old ^ changes


def train(seed, codec=z.Clock):
    rw, r0, r1 = [a.stream(seed, 1, k) for k in range(3)]
    links = a.wiring(seed)[0]
    counts = np.ones((2, 64), int)
    for i in range(256):
        x, y = draw(rw, i % 2, links)
        first = l.u.m.recover(codec.observe(x, r0, (2012, 2014)))
        last = l.u.m.recover(codec.observe(y, r1, (2014, 2016)))
        counts[i % 2, int((first ^ last) @ (1 << np.arange(6)))] += 1
    assert np.all(counts.sum(1) == 192)
    return counts


def release(seed, block, k, span=None):
    left_edge, right_edge = m.window(seed, block, k) if span is None else span
    links = a.wiring(seed)[0]
    cut = r.split(seed, block, k)
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    extra = a.stream(seed, 86 + block, k).random(24)
    for n in range(24):
        old, now = draw(rw, k % 2, links)
        past = z.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = z.make(left, w, (2018, 2020), a.TRAIN, 0)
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
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut or (k >= 4 and n + 1 > cut and extra[n] < 0.4):
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if left_edge <= n + 1 < right_edge else prob):
            mode ^= 1


def normal(seed, block, k):
    return release(seed, block, k, span=(25, 25))


def training(seed):
    counts = train(seed)
    prior = np.zeros(16)
    for block in range(2):
        for k in range(8):
            state = l.start()
            signs = []
            for row, ev in l.sample(seed, block, k, counts, normal):
                signs.append(row[6])
                state, mass = l.advance(state, ev, signs)
                prior += np.log(mass)
    traces = [
        l.sample(seed, block, k, counts, release) for block in (2, 3) for k in range(8)
    ]
    return counts, prior, traces


def fit(seed):
    counts, prior, traces = training(seed)
    data = c.pack(traces)
    weights = [c.learn(data, prior, context) for context in (True, False)]
    for coef in weights:
        rule = c.policy(coef)
        ll = sum(
            np.log(b.mode(st) @ ev)
            for trace in traces
            for st, (_, ev) in zip(b.run(trace, prior, rule=rule), trace, strict=True)
        )
        assert (
            abs(float(c.cost(data, prior, torch.tensor(coef))) + ll / len(traces))
            < 1e-10
        )
    return counts, prior, weights


def batch(seed):
    params = fit(seed)
    return [d.trial(seed, k, params, release=release) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
