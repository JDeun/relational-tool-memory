"""Immutable probe ledger with a fixed width reconstruction for earlier corrections."""

import json

import numpy as np
import rtm_repair_memodaydory_ebonyjay as e
from rtm_repair_memodaydory_swiftprion import blocks, same

f, g, p, d, m, h = e.f, e.g, e.p, e.d, e.m, e.h
SEEDS = range(78301001, 78301004)


def pending(x, param, ids, indices):
    rows = []
    for ix in blocks(indices):
        s = f.track(x[ix], param)
        rows.append(e.build(s, param, ids[ix])[0])
    return e.Memory(
        *(np.concatenate(z)[: len(indices)] for z in zip(*rows, strict=True))
    )


def resolve(q, facts, state, y):
    prior, post = e.revise(state, y)
    code = e.pack(state)
    signs = e.unpack(code, y)
    assert np.array_equal(np.sign(prior), signs)
    answer = m.infer(facts.side, facts.reading, p.take(signs, q))
    return (*state, code, prior, post, answer)


def edits(rng, w, param, when):
    good = d.prefix(w)
    old = good.copy()
    half = np.arange(len(good)) % 2 == 0
    if when == "last":
        eligible = half
    else:
        time = np.arange(7)[None, :, None]
        ok = (abs(good).sum(3) > 0) & (time < 4 if when == "before" else time >= 4)
        eligible = half & ok.any((1, 2))
        pos = (rng.random(ok.shape) * ok).reshape(len(ok), -1).argmax(1)
        slot = pos % 4
        dev = np.flatnonzero(eligible)
        old[dev, pos[dev] // 4, slot[dev]] *= -1
    ids = g.choices(f.track(old, param), param)["pair"]
    y = d.history(w, ids)[:, -1].sum((1, 2))
    initial = y.copy()
    if when == "last":
        eligible = eligible & (y != 0)
        initial[eligible] *= -1
        slot = ids // 2
    return (old, good), (initial, y), ids, eligible, slot


def check(rng, w, param, when):
    hist, values, ids, eligible, slot = edits(rng, w, param, when)
    facts = h.query(w)
    allrows = np.arange(len(ids))
    dev = allrows[eligible]
    targets = np.zeros(w.task.shape, bool)
    targets[dev, slot[dev]] = True
    peer = eligible[:, None] & ~targets
    refs = [
        resolve(w.task, facts, pending(x, param, ids, allrows), y)
        for x, y in zip(hist, values, strict=True)
    ]
    assert same([r[~eligible] for r in refs[0]], [r[~eligible] for r in refs[1]])
    state = e.Memory(*(v.copy() for v in refs[0][:5]))
    restored = []
    for i in (1, 0, 1):
        if when != "last" and len(dev):
            new = pending(hist[i], param, ids, dev)
            for dest, val in zip(state, new, strict=True):
                dest[dev] = val
        got = resolve(w.task, facts, state, values[i])
        restored.append(int(same(got, refs[i])))
    hit0, hit1 = [(r[-1] == facts.result).all(-1) for r in refs]
    changed = (refs[0][-1] != refs[1][-1]).any(-1)

    def grade(idx):
        return [
            int((idx & row).sum()) for row in [idx, changed, hit1 & ~hit0, hit0 & ~hit1]
        ]

    return {"exact": restored, "own": grade(targets), "other": grade(peer)}


def trial(seed):
    rng = np.random.default_rng(seed)
    param = d.train(rng)
    out = []
    for mode in d.MODES:
        w = d.draw(rng, 64, mode)
        out.append({k: check(rng, w, param, k) for k in ("before", "after", "last")})
    return out


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
