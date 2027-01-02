"""Recover the probability path and the internal projection with logged actions held fixed."""

import json

import numpy as np
import rtm_repair_memodaydory_marshkite as t
import torch

c, m, a = t.c, t.m, t.a
SEEDS = range(74101001, 74101003)
MODES = ("late", "deep", "bayes")


def edit(rng, w, kind):
    clean = c.record(w)
    old = c.Record(*(z.copy() for z in clean))
    ok = (
        ((old.arrived == 0) & (old.action == 0))
        if kind == "late"
        else np.isin(old.action, (1, 2))
    )
    # At most one eligible record in each device. Selection does not use its outcome.
    dev = np.flatnonzero(ok.any((1, 2)))
    pick = (rng.random(ok.shape) * ok).reshape(len(ok), -1).argmax(1)[dev]
    pos, slot = pick // 4, pick % 4
    ix = (dev, pos, slot)
    if kind == "late":
        pair = c.execute(w.direction[dev], w.source[ix], w.link[ix], 0)
        clean.left[ix] = pair[:, 0]
        clean.right[ix] = pair[:, 1]
        clean.arrived[ix] = c.T
    else:
        old.right[ix] *= -1
    return [m.evidence(log) for log in (old, clean)], dev, pos, slot


def blocks(dev):
    if not len(dev):
        return []
    return np.pad(dev, (0, (-len(dev)) % 16), mode="edge").reshape(-1, 16)


def internal(system, x, q, mode):
    _, base, bank, _ = system
    p = bank[mode]
    a0, a1, task = t.pack(x, q)
    h = t.hidden(base, a0, a1, p, mode)
    value = t.scalar(h, p, task)
    return h.numpy().reshape(-1, 4, 8), value.numpy().reshape(-1, 4)


def compute(system, x, q, mode, prev=None, pos=0):
    if mode != "bayes":
        return internal(system, x, q, mode)
    param = system[0][1]
    start = prev[:, pos - 1] @ param[1] if pos else None
    now, path, _, _ = a.forward(param, x[:, pos:], start)
    if pos:
        path = np.concatenate((prev[:, :pos], path), 1)
    return path, a.read(param, now, q)[0]


def rebuild(system, x, q, mode):
    out = [compute(system, x[ix], q[ix], mode) for ix in blocks(np.arange(len(q)))]
    return tuple(np.concatenate(row) for row in zip(*out, strict=True))


def repair(system, prev, x, q, mode, dev, pos):
    result, score = [z.copy() for z in prev]
    for j in np.unique(pos) if mode == "bayes" else [0]:
        use = dev[pos == j] if mode == "bayes" else dev
        for ix in blocks(use):
            value, pred = compute(system, x[ix], q[ix], mode, prev[0][ix], j)
            chosen, first = np.unique(ix, return_index=True)
            result[chosen] = value[first]
            score[chosen] = pred[first]
    return result, score


def same(u, v):
    return all(x.tobytes() == y.tobytes() for x, y in zip(u, v, strict=True))


def audit(system, edits, q, facts, mode):
    hist, dev, pos, slot = edits
    refs = [rebuild(system, x, q, mode) for x in hist]

    def answer(row):
        return m.infer(facts.side, facts.reading, row[1])

    other = np.ones(len(q), bool)
    other[dev] = False
    assert same([z[other] for z in refs[0]], [z[other] for z in refs[1]])
    path = refs[0]
    exact = []
    for i in (1, 0, 1):
        path = repair(system, path, hist[i], q, mode, dev, pos)
        exact.append(
            int(same(path, refs[i]) and np.array_equal(answer(path), answer(refs[i])))
        )
    old, new = map(answer, refs)
    hit, now = [(pred == facts.result).all(-1) for pred in (old, new)]
    target = np.zeros_like(q, bool)
    target[dev, slot] = True
    peers = (~other[:, None]) & ~target
    tally = np.stack(
        (
            np.ones_like(q),
            refs[0][1] != refs[1][1],
            (old != new).any(-1),
            now & ~hit,
            hit & ~now,
        ),
        2,
    )
    return {
        "exact": exact,
        "target": tally[target].sum(0).tolist(),
        "peer": tally[peers].sum(0).tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system = t.fit(seed, rng, MODES[:2])
    rows = []
    for env in range(len(c.TEST)):
        w = c.draw(rng, 128, env)
        facts = c.query(w)
        out = {}
        for kind in ("late", "error"):
            changed = edit(rng, w, kind)
            out[kind] = {k: audit(system, changed, w.task, facts, k) for k in MODES}
        rows.append(out)
    return {"env": rows, "general": system[3]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
