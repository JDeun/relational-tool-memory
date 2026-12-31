"""Distinguish relabeling a latent orientation from editing acquired state."""

import json

import numpy as np
from rtm_repair_memodaydory_freshcoastwren import (
    Full,
    Joint,
    Memory,
    a,
    classify,
    damage,
    h,
    initial,
    m,
    moments,
    prepare,
    q,
    replay,
    score,
    train,
    transfer,
    variant,
    votes,
    x,
)

SEEDS = range(305501001, 305501009)


def disturb(b, exchange):
    v = b.v
    if exchange:
        return np.roll(v, 3, axis=0)
    return v[:, 0].sum(1)[:, None, None] * v.sum(0)


def offsets(rows, routes):
    return [q.a.summary(rows[4 + i :: 4], tuple(routes)) for i in range(4)]


def run(seed, k, kind, interrupt, coef, flips, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    start = initial(ar, coef)
    bank = {
        t: Joint(start, ar, models["memory"], t)
        for t in ("memory", "negative", "switch_now", "erase_now")
    }
    fixed = Memory(start, ar, models, "fixed")
    ref = Full(start, ar, models["memory"])
    b = bank["memory"]
    entries = []
    error = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        p, _ = votes(fixed.prior(), masks, pre)
        i = q.rank(p.max(2).sum(1))
        if t >= 4 and t % 4 == 0:
            for tag in ("switch_now", "erase_now"):
                g = bank[tag]
                g.v = disturb(b, tag == "switch_now")
                g.last = b.last.copy()
                error = max(error, float(abs(g.v.sum(0) - b.v.sum(0)).max()))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"] = fixed.see(row, mask, pack)
        direct = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(direct - y).max()),
            float(abs(b.v - np.stack([moments(p) for p in ref.p])).max()),
            float(abs(b.v - disturb(bank["negative"], True)).max()),
            float(abs(y - pred["negative"]).max()),
        )
        if t < 4 or t % 4 == 0:
            for tag in ("switch_now", "erase_now"):
                error = max(error, float(abs(pred[tag] - y).max()))
                assert q.rank(pred[tag]) == q.rank(y)
        assert q.rank(y) == q.rank(direct) == q.rank(pred["negative"]) and error < 1e-10
        pred["direct"] = direct
        entries.append((row, mask, pack, pred, b.snap(y)))
    routes = {k: (0, k) for k in entries[0][3]}
    out, rows = score([(logs, entries)], routes)
    out["offsets"] = offsets(rows, routes)
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries)
    assert before == replay(ar, coef, models, False, entries) and good == replay(
        clean, coef, models, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        lagged=True,
        pulse=True,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                models,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
