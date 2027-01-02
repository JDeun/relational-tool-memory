"""Pair all six masks using one service trajectory and pre-observation weights."""

import json

import numpy as np
from rtm_repair_memodaydory_maplehilltern import MASK
from rtm_repair_memodaydory_meadowridgekite import (
    Trust,
    a,
    adjust,
    classify,
    d,
    damage,
    h,
    live,
    m,
    own,
    q,
    read,
    restore,
    transfer,
    variant,
    x,
)

SEEDS = range(298101001, 298101009)
ARMS = ("memory", "direct", "once", "discard", "smooth", "half", "latch")


def flip_records(raw, flips):
    return [(t, y ^ int(f), b) for (t, y, b), f in zip(raw, flips, strict=True)]


def state_step(reader, row, mask, pack, locked):
    p = reader.p
    obs = d.like(row, mask)
    lo, hi = [bank.prior() * obs for bank in reader.bank]

    def posterior(v):
        joint = v * lo + (1 - v) * hi
        return read(joint / joint.sum(), mask, pack)

    locked = locked or p < 0.45
    v = adjust(p, "memory")
    main, snap = reader.update(row, mask, pack)
    ref = posterior(v)
    reader.err = max(reader.err, float(abs(main - ref).max()))
    assert reader.err < 1e-10 and q.rank(main) == q.rank(ref)
    pred = {
        "memory": main,
        "direct": ref,
        "once": posterior(1.0),
        "discard": posterior(0.0),
        "smooth": posterior(p),
        "half": posterior(0.5),
        "latch": posterior(0.0 if locked else v),
    }
    return pred, snap, locked


def evaluate(archive, entries, coef):
    reader = Trust(archive, coef, "memory", verify=False)
    result = []
    locked = False
    for row, mask, pack, pred, _ in entries:
        guesses, snap, locked = state_step(reader, row, mask, pack, locked)
        reader.err = max(
            reader.err, float(abs(guesses["discard"] - pred["memory"]).max())
        )
        assert reader.err < 1e-10 and q.rank(guesses["discard"]) == q.rank(
            pred["memory"]
        )
        result.append((row, mask, pack, guesses, snap))
    return result, reader.path + [reader.p], reader.err


def score(entries, curve):
    routes = {k: (0, k) for k in ARMS}
    rows = [
        q.v.c.record([(row, pred)], routes, False, n)
        for n, (row, _, _, pred, _) in enumerate(entries)
    ]
    by = np.zeros((3, 4), int)
    for p, r in zip(curve[:20], rows, strict=True):
        j = 0 if p < 0.45 else 2 if p > 0.55 else 1
        by[j] += [1, *(int(all(r[0][k])) for k in ("memory", "once", "discard"))]
    out = q.a.summary(rows, ARMS)
    out.update(bands=by.tolist(), curve=curve)
    return out


def index(flips):
    return next(i for i, f in enumerate(MASK) if np.array_equal(f, flips))


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    raw, logs = transfer(events, k % 2, [False] * 4)
    entries, err = live(events, raw, k % 2, coef, "discard")
    trials = []
    for f in MASK:
        z = flip_records(raw, f)
        answers, curve, eps = evaluate(z, entries, coef)
        trials.append((z, answers, curve))
        err = max(err, eps)
    own.grade([logs + [(v[0], v[3]) for v in entries]])
    arms = []
    for f, (z, answers, curve) in zip(MASK, trials, strict=True):
        row = score(answers, curve)
        row["revised"] = restore(z, f, answers, coef)
        arms.append(row)
    idx = index(flips)
    out = arms[idx].copy()
    out.update(
        kind=kind,
        interrupt=interrupt,
        damage=classify(flips),
        corrupt=any(flips),
        error=err,
        paired=arms,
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
