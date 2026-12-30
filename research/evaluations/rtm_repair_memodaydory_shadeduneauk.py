"""Bound the cost of deferring the full two-law filter on live observations."""

import json

import numpy as np
import rtm_repair_memodaydory_brookwillowtern as b
import rtm_repair_memodaydory_mistleaflark as h
from rtm_repair_memodaydory_brookwillowtern import a, f, g, m, r, u, v, z

SEEDS = range(256501001, 256501005)
ARMS = (
    "memory",
    "direct",
    "analytic",
    "strict",
    "fast",
    "single",
    "repeat",
    "late",
    "opposite",
    "now",
)


def start():
    j = np.full((3, 2, 2), 1 / 12)
    return j, np.stack((j.sum(0), np.zeros((2, 2))))


def step(state, ev, signs, external=False):
    joint, table = state
    before, again = joint * (table / joint.sum(0))[:, None]
    if external:
        full = np.stack((before, joint - before - again, again))
        nxt = u.step(full, ev, signs)
        return nxt.sum(0), nxt[[0, 2]].sum(1)
    # Keep two 2 x 2 tables plus the joint lag, direction, mode distribution.
    flip = u.rates(signs)

    def next_mode(q):
        evidence = q * ev
        return (evidence * (1 - flip) + evidence[:, :, ::-1] * flip) / (
            joint * ev
        ).sum()

    moved = before * u.hazard(len(signs))
    switched = moved[:, ::-1]
    churn = 0.4 * (again[:, ::-1] - again)
    total = next_mode(joint - moved + switched + churn)
    tables = np.stack(
        (
            next_mode(before - moved).sum(0),
            next_mode(again + churn + 0.5 * switched).sum(0),
        )
    )
    return total, tables


def posterior(state):
    early, recurrent = state[1].sum((1, 2))
    return recurrent + 0.5 * early


def backward(log, signs, depth=3):
    n = len(log)
    if n == 0:
        return 0.5, 0.5
    first = max(n - depth, 0)
    msg = np.broadcast_to(np.eye(2), (3, 3, 2, 2, 2))
    for j in range(n - 1, first - 1, -1):
        rate = u.rates(signs[: j + 1])[None, :, :, :, None]
        pre, left, right = msg * (1 - rate) + msg[:, :, :, ::-1] * rate
        switch = u.hazard(j + 1)
        stay = pre * (1 - switch) + 0.5 * switch * (left[:, ::-1] + right[:, ::-1])
        msg = (
            np.stack((stay, left, 0.6 * right + 0.4 * right[:, ::-1])) * log[j][:, None]
        )
    if first == 0:
        vec = msg[0].sum((0, 1, 2))
        p = vec[1] / vec.sum()
        return p, p
    live = msg[:1] if first < 6 else msg[1:] if first >= 18 else msg
    q = live[..., 1] / live.sum(-1)
    return float(q.min()), float(q.max())


def calibrate(samples):
    widths = np.full(2, -1.0)
    for stream in samples:
        full = u.start()
        small = start()
        signs = []
        for row in stream:
            group = int(0.4 <= posterior(small) <= 0.6)
            diff = abs(u.mode(full)[1] - b.mode(small)[1])
            widths[group] = max(widths[group], diff)
            signs.append(row[6])
            ev = row[3].sum(1)
            full = u.step(full, ev, signs)
            small = step(small, ev, signs)
    return np.where(widths < 0, 1.0, widths)


def route(stream, widths, broken=False, external=False):
    cache = None
    cursor = 0
    small = start() if widths is not None else None
    rows = []
    log = []
    signs = []
    for n, row in enumerate(stream):
        mat, pool, bit = row[3], row[5], row[6]
        if broken and n in (3, 9, 15):
            bit = 1 - bit
        coarse = (0.04, 0.96) if n else (0.5, 0.5)
        j = h.certify(mat, pool, *coarse)
        stage = 0
        cost = 0
        bounds = coarse
        group = None
        p = None
        if small is not None:
            p = b.mode(small)[1]
            group = int(0.4 <= posterior(small) <= 0.6)
        if j is None:
            stage = 1
            bounds = backward(log, signs)
            j = h.certify(mat, pool, *bounds)
        if j is None and small is not None:
            stage = 2
            left = max(bounds[0], p - widths[group])
            right = min(bounds[1], p + widths[group])
            if left <= right:
                j = h.certify(mat, pool, left, right)
        if j is None:
            stage = 3
            if cache is None:
                cache = u.start()
            cost = n - cursor
            while cursor < n:
                cache = u.step(cache, log[cursor], signs[: cursor + 1])
                cursor += 1
            j = g.pick(mat, u.mode(cache), pool)
        snap = (
            None if cache is None else cache.tobytes(),
            cursor,
            None if small is None else b.stamp(small).tobytes(),
        )
        rows.append((j, stage, cost, bounds, p, group, snap))
        log.append(mat.sum(1))
        signs.append(bit)
        if small is not None and n < 23:
            small = step(small, log[-1], signs, external)
    assert sum(t[2] for t in rows) == cursor
    return rows


def restore(stream, widths, base):
    damaged = None
    for flag in (True, False, True, False):
        rows = route(stream, widths, flag)
        if flag and damaged is None:
            damaged = rows
        assert rows == (damaged if flag else base)
    return damaged


def validate(seed, k, counts, widths):
    trace = u.sample(seed, 4, k, counts)
    base = route(trace, widths)
    ref = route(trace, widths, external=True)
    strict = route(trace, None)
    broken = restore(trace, widths, base)
    full = u.start()
    signs = []
    pending = []
    for n, (_, s, i, mat, out, pool, bit, _) in enumerate(trace):
        j, stage, steps, (low, high), p, group, snap = base[n]
        assert abs(ref[n][4] - p) < 1e-12 and ref[n][:3] == base[n][:3]
        origin = u.mode(full)
        _, (single, repeat) = u.types(full)
        assert low - 1e-12 <= origin[1] <= high + 1e-12
        off = abs(origin[1] - p) > widths[group] + 1e-12
        exact = g.pick(mat, origin, pool)
        assert strict[n][0] == exact
        if stage != 2 or not off:
            assert j == exact
        prior = np.array([1 - p, p])
        ids = {
            "memory": j,
            "direct": ref[n][0],
            "analytic": exact,
            "strict": strict[n][0],
            "fast": g.pick(mat, prior, pool),
            "single": g.pick(mat, single, pool),
            "repeat": g.pick(mat, repeat, pool),
            "late": b.late(mat, pool, prior),
            "opposite": g.pick(mat, prior[::-1], pool),
            "now": f.rank(mat.ravel() @ pool),
        }
        test = n in (6, 12, 18)
        diag = {
            "revision": int(test),
            "restored": int(test and broken[n][0] != j),
            "safe": int(stage == 0),
            "bound": int(stage == 1),
            "trust": int(stage == 2),
            "detail": int(stage == 3),
            "steps": steps,
            "strict": strict[n][2],
            "strictask": int(strict[n][1] == 3),
            "behind": max(0, steps - 1),
            "backward": min(3, n) if stage else 0,
            "weak": group,
            "miss": int(off),
            "risk": int(off and stage == 2),
            "allocated": int(n == 23 and snap[0] is not None),
        }
        pending.append(
            (
                s,
                {name: out[x] for name, x in ids.items()},
                {name: i for name in ids},
                diag,
            )
        )
        if n < 23:
            signs.append(bit)
            full = u.step(full, mat.sum(1), signs)
    return v.finish(pending, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = m.train(seed, z.Clock)
    widths = calibrate(b.training(seed, counts))
    return [validate(seed, k, counts, widths) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
