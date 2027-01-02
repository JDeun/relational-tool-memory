"""Control transferred masks while letting policies choose their own requests."""

import json

import numpy as np
from rtm_repair_memodaydory_tealpondpipit import (
    ARMS,
    MASK,
    Trust,
    a,
    adjust,
    classify,
    damage,
    h,
    index,
    m,
    own,
    q,
    restore,
    score,
    state_step,
    transfer,
    variant,
    x,
)

SEEDS = range(298301001, 298301009)


def select_weight(tag, p, locked):
    if tag == "discard" or (tag == "latch" and locked):
        return 0.0
    if tag == "once":
        return 1.0
    return adjust(p, "memory" if tag == "latch" else tag)


def simulate(seed, k, kind, interrupt, coef, f, tag):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = transfer(events, k % 2, f)
    reader = Trust(archive, coef, "memory", verify=False)
    entries = []
    locked = False
    for event in events:
        weight = select_weight(tag, reader.p, locked or reader.p < 0.45)
        g = weight * reader.bank[0].prior() + (1 - weight) * reader.bank[1].prior()
        pre = q.tools.prepare(event, x.law(k % 2), g.sum(0))
        masks = q.bits(event)
        p = x.forecast(g, masks, pre[2], pre[4])
        idx = x.select(p)
        row, known = q.tools.observe(event, pre, idx)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[idx]
        pred, snap, locked = state_step(reader, row, mask, pack, locked)
        checked = own.answer(p, idx, row[7][1])
        reader.err = max(reader.err, float(abs(checked - pred[tag]).max()))
        assert reader.err < 1e-10 and q.rank(checked) == q.rank(pred[tag])
        entries.append((row, mask, pack, pred, snap))
    return archive, logs, entries, reader.path + [reader.p], reader.err


def run(seed, k, kind, interrupt, coef, flips):
    def sim(f, tag):
        return simulate(seed, k, kind, interrupt, coef, f, tag)

    idx = index(flips)
    trials = [sim(f, "memory") for f in MASK]
    controls = [sim(flips, tag) for tag in ARMS[2:]]
    allruns = trials + controls
    raw = trials[0][0]
    for (archive, _, _, _, _), f in zip(
        allruns, [*MASK, *([flips] * len(controls))], strict=True
    ):
        for (t, y, b), (u, z, c), e in zip(raw, archive, f, strict=True):
            assert y == z ^ int(e) and b == c and np.array_equal(t, u)
    own.grade(
        [logs + [(v[0], v[3]) for v in entries] for _, logs, entries, _, _ in allruns]
    )
    paired = []
    for (archive, _, entries, curve, _), f in zip(trials, MASK, strict=True):
        row = score(entries, curve)
        row["revised"] = restore(archive, f, entries, coef)
        paired.append(row)
    routes = {tag: (max(0, i - 1), tag) for i, tag in enumerate(ARMS)}
    histories = [t[2] for t in [trials[idx], *controls]]
    rows = [
        q.v.c.record([(v[0], v[3]) for v in fs], routes, False, n)
        for n, fs in enumerate(zip(*histories, strict=True))
    ]
    out = q.a.summary(rows, ARMS)
    out.update(
        affected=[
            sum(t[2][j][0][2] != trials[0][2][j][0][2] for j in range(20))
            for t in trials
        ],
        revised=paired[idx]["revised"],
        kind=kind,
        interrupt=interrupt,
        damage=classify(flips),
        corrupt=any(flips),
        error=max(t[-1] for t in allruns),
        paired=paired,
        chosen=idx,
    )
    return out


def batch(first, i, coef):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            damage(first + i, k, variant(first, k, i)),
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    fit = m.fit(seeds[0] + 50000)
    reports = [batch(seeds[0], i, fit[1]) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
