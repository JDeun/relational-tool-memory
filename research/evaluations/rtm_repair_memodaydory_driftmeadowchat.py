"""Compress the state into current groups and test when to transport mass."""

import json

import numpy as np
import rtm_repair_memodaydory_amberpinewren as prev
from rtm_repair_memodaydory_amberpinewren import a, b, f, lut, q, x

SEEDS = range(282501001, 282501009)
FIRST = x.MAP[1, 1]
SECOND = x.MAP[2, 2]
# Transport from the first change to a second change, expressed in current groups.
AGAIN = SECOND[np.argsort(FIRST)]
BACK = np.argsort(FIRST)


def rates(n, tag):
    if tag == "still":
        return 0.0, 0.0, 0.0
    if tag == "even":
        return (0.75 / 23, 0.25 / 23, 0.25 / 23) if n < 24 else (0.0, 0.0, 0.0)
    return (
        0.15 if 6 <= n <= 10 else 0.0,
        0.05 if 15 <= n <= 19 else 0.0,
        0.05 if 15 <= n <= 19 else 0.0,
    )


def transport(group, n, tag):
    r = rates(n, tag)
    moved = (1 - sum(r)) * group
    for p, index in zip(r, (FIRST, BACK, AGAIN), strict=True):
        if p:
            moved[:, index] += p * group
    v = 0.46 if 6 <= n < 16 else 0.42
    return (1 - v) * moved + v * moved[:, :, ::-1]


def compact(records, tag, omit=None):
    only = tag == "groups"
    state = np.full(10, 0.1) if only else np.full((2, 10, 2), 0.025)
    frames = []
    for n, (row, pack, mask, _, joint, _) in enumerate(records):
        gm = np.broadcast_to(state[None, :, None] / 4, (2, 10, 2)) if only else state
        ev = row[3]
        post = x.decode(gm, mask, ev)
        ans = post.ravel() @ pack[2]
        if n == omit:
            posterior = gm
        else:
            mass = gm * np.stack([ev, q.swap(ev, mask)])
            posterior = mass / mass.sum()
        w = posterior[1].sum()
        updated = transport(posterior, n + 1, tag)
        state = updated.sum((0, 2)) if only else updated
        assert abs(state.sum() - 1) < 1e-10 and state.size == (10 if only else 40)
        frames.append((state.tobytes(), ans, prev.regret(joint, w, ans)))
    return frames


def attach(records, loss, pivot):
    for tag in ("timed", "still", "even", "groups"):
        seq = compact(records, tag)
        loss[tag] = [entry[2] for entry in seq]
        for r, (_, ans, _) in zip(records, seq, strict=True):
            r[3][tag] = ans
        if tag == "timed":
            damaged = compact(records, tag, pivot)
            for omit in (None, pivot, None):
                checked = compact(records, tag, omit)
                for (s, p, _), (ref, y, _) in zip(
                    checked, seq if omit is None else damaged, strict=True
                ):
                    assert s == ref and p.tobytes() == y.tobytes()
            changes = sum(
                q.rank(a[1]) != q.rank(b[1]) for a, b in zip(seq, damaged, strict=True)
            )
    return changes


def run(seed, k, kind, interrupt, weights, model, bank, params):
    records, ref = x.live(
        x.release(seed, k, kind, interrupt, x.truth(seed, k)),
        k % 2,
        weights,
        model,
        bank,
    )
    pivot = q.v.c.pivot(seed, k) - 1
    bad = x.check(records, ref, pivot)
    losses = {"dense": prev.estimate(records, k, params, "dense", "dense")}
    changed = attach(records, losses, pivot)
    result = x.report(seed, k, kind, interrupt, records, bad)
    result.update(loss=losses, omitted=changed)
    return result


def batch(seed, idx, weights, model, bank):
    params = q.j.h.fit(seed)
    return [
        run(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            params,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    reports = [batch(s, i, weights, model, bank) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {"version": a.version(), "batches": reports}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
