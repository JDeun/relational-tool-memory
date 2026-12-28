"""Local retraction with an immutable action ledger and a learned change objective."""

import json

import numpy as np
import rtm_repair_memodaydory_meadowpetrel as r
import torch
from rtm_repair_memodaydory_swiftprion import blocks

b, m, t, o, h = r.b, r.m, r.t, r.o, r.h
SEEDS = range(76301001, 76301003)
MODES = ("change", "deep", "bayes")


def edit(rng, w, param, kind):
    op = b.actions(b.proposal(w, param))
    log = h.record(w, op)
    clean = m.evidence(log)
    old = clean.copy()
    ok = (
        (op == 0) & (log.arrived == 0) & (w.due[..., 0] < 99)
        if kind == "late"
        else np.isin(op, (1, 2)) & (log.arrived > 0)
    )
    ok[:, -1] = False
    ok[rng.permutation(len(ok))[: len(ok) // 2]] = False
    dev = np.flatnonzero(ok.any((1, 2)))
    pick = (rng.random(ok.shape) * ok).reshape(len(ok), -1).argmax(1)[dev]
    pos, slot = pick // 4, pick % 4
    ix = dev, pos, slot
    if kind == "late":
        pair = h.execute(*(v[ix] for v in w[:4]), 0)
        clean[dev, pos, slot, 0] = pair.prod(1)
    else:
        old[ix] *= -1
    assert np.all((clean != old).sum((1, 2, 3)) == ok.any((1, 2)))
    return [old, clean], dev, pos, slot


def compute(system, x, q, mode, prev=None, pos=0):
    param, _, base, bank, _ = system
    if mode != "bayes":
        p = bank[mode]
        a0, a1, task = t.pack(x, q)
        z = t.hidden(base, a0, a1, p, r.MODES[mode])
        value = t.scalar(z, p, task)
        return z.numpy().reshape(-1, 4, 8), value.numpy().reshape(-1, 4)
    start = o.step(prev[:, pos - 1], param[1], 0.1) if pos else None
    now, path, _ = o.forward(x[:, pos:], param, 4, 0.1, start)
    if pos:
        path = np.concatenate((prev[:, :pos], path), 1)
    return path, o.read(now, param, q)[0]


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
            int(same(path, refs[i]) and same([answer(path)], [answer(refs[i])]))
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
    system = r.fit(seed, rng, MODES[:2])
    rows = []
    for env in range(4, 10):
        w = h.draw(rng, 128, env)
        facts = h.query(w)
        out = {}
        for kind in ("late", "error"):
            changed = edit(rng, w, system[0], kind)
            out[kind] = {k: audit(system, changed, w.task, facts, k) for k in MODES}
        rows.append(out)
    return {"env": rows, "general": system[-1]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
