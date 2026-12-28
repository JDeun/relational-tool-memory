"""Counterfactual influence after a single corrected or delayed observation."""

import json

import numpy as np
import rtm_repair_memodaydory_riverharrier as t
import torch

a, l, r, c, w, d = t.a, t.l, t.r, t.c, t.a.w, t.a.d
SEEDS = range(72101001, 72101003)
MODES = ("write", "plain", "local_only")


def edit(log, pos, slots, kind):
    ix = (4 * np.arange(len(slots)) + slots) * l.T + pos
    confirm = log.arrived[ix] > 0
    dev = np.flatnonzero(confirm if kind == "late" else ~confirm)
    rows = ix[dev]
    old = log._replace(
        reading=log.reading.copy(),
        arrived=log.arrived.copy(),
        confirmed=log.confirmed.copy(),
    )
    if kind == "late":
        old.arrived[rows] = 0
        old.confirmed[rows] = -1
    else:
        old.reading[rows] ^= 1
    return old, dev


def build(base, p, x, k):
    return torch.cat([t.states(base, v, p, k) for v in x.split(16)])


def repair(base, p, history, x, k, dev, pos):
    h = history.clone()
    if len(dev):
        for rows in np.pad(dev, (0, (-len(dev)) % 16), mode="edge").reshape(-1, 16):
            start = history[rows, pos - 1] if pos else None
            updates = t.states(base, x[rows][:, pos:], p, k, start)
            keep, ix = np.unique(rows, return_index=True)
            h[keep, pos:] = updates[ix]
    return h


def same(left, right):
    return all(x.tobytes() == y.tobytes() for x, y in zip(left, right, strict=True))


def compare(system, b, z, old, dev, slots, pos, k):
    model, base, bank, _ = system
    m = model[0]
    p = bank["write" if k == "local_only" else k]
    xs = [t.inputs(a.evidence(m, log)) for log in (old, b.past)]
    paths = [build(base, p, x, k) for x in xs]
    o = b.query
    h, v = l.g.signal(m, o)

    def forecast(path, obs=None):
        trust = t.read(path[:, -1], p).numpy().reshape(-1, 1)
        prior = c.norm(h + v * trust)
        plans, link = r.plan(m, o, {"arm": prior})
        pick, j = plans["arm"]
        if obs is None:
            return pick
        action, reading = obs
        pred, cause = d.predict(j, link, action, reading)
        mass = j[np.arange(len(action)), action, reading]
        prob = d.h.blend(link, mass / mass.sum(1, keepdims=True))
        return trust, pick, cause, pred, prior, prob

    action = forecast(paths[0])
    obs = action, w.probe(o, z, action)
    before, after = [forecast(path, obs) for path in paths]
    others = np.ones(len(slots), bool)
    others[dev] = False
    assert same(
        [path.numpy()[others] for path in paths[:1]], [paths[1].numpy()[others]]
    )

    def check(mask):
        return same([x[mask] for x in before], [x[mask] for x in after])

    assert check(others.repeat(4))
    target = np.zeros(len(action), bool)
    target[4 * dev + slots[dev]] = True
    if k == "local_only":
        assert check(~target)
    truth = w.fire(o, z) @ r.KEY
    group = ~others.repeat(4) & ~target
    good = before[3][:, 2] == truth
    now = after[3][:, 2] == truth
    events = np.column_stack(
        (
            np.ones_like(good),
            before[0] != after[0],
            before[1] != after[1],
            before[2] != after[2],
            before[3][:, 2] != after[3][:, 2],
            now & ~good,
            good & ~now,
        )
    )
    path = paths[0]
    exact = []
    for j in (1, 0, 1):
        path = repair(base, p, path, xs[j], k, dev, pos)
        matches = path.numpy().tobytes() == paths[j].numpy().tobytes() and same(
            forecast(path, obs), (before, after)[j]
        )
        exact.append(int(matches))
    return {
        "exact": exact,
        "target": events[target].sum(0).tolist(),
        "peer": events[group].sum(0).tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system = t.fit(seed, rng, MODES[:2])
    out = []
    for mode in range(len(l.TEST)):
        b, z = l.batch(rng, 128, mode)
        slots = rng.integers(4, size=128)
        pos = (seed + mode) % l.T
        row = {}
        for kind in ("late", "error"):
            old, dev = edit(b.past, pos, slots, kind)
            row[kind] = {
                k: compare(system, b, z, old, dev, slots, pos, k) for k in MODES
            }
        out.append(row)
    return {"env": out, "general": system[3]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
