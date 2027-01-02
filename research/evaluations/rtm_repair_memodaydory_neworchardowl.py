"""Separate changes in probability from changes in the attainable winning class."""

import json

import numpy as np
from rtm_repair_memodaydory_eveningcoastlark import Exact, Mix, replay
from rtm_repair_memodaydory_goldcliffchat import Blend, distance, train
from rtm_repair_memodaydory_willowcoastrobin import (
    a,
    classify,
    damage,
    evaluate,
    initial,
    m,
    moments,
    prepare,
    q,
    release,
    schedule,
    score,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(309301001, 309301009)


def possible(y, left, right):
    j = q.rank(y)
    slope = right - left
    low, high = 0.0, 1.0
    points = [0.0, 1.0]
    for k in range(4):
        c = left[j] - left[k] + 1e-10
        a = slope[j] - slope[k]
        if a > 0:
            low = max(low, -c / a)
        elif a < 0:
            high = min(high, -c / a)
        elif c < 0:
            low = 2.0
        for i in range(k):
            if slope[i] != slope[k]:
                v = (left[k] - left[i]) / (slope[i] - slope[k])
                if 0 < v < 1:
                    points.append(v)
    best = min(max(left + t * slope) - (left[j] + t * slope[j]) for t in points)
    assert ((low <= high) == (best <= 1e-10)) or abs(best - 1e-10) < 1e-14
    return [
        int(j not in (q.rank(left), q.rank(right))),
        int(best > 1e-10 and low > high),
    ]


def run(seed, k, kind, interrupt, coef, flips, models, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {"memory": Mix(p, ar, models["memory"], "memory")}
    for key in ("cut", "joint", "adjust"):
        bank[key] = Exact(p, ar, models[key], key)
    bank["external"] = Blend(p, ar, models["external"])
    bank["zero"] = Exact(p, ar, models["memory"], "cut")
    bank["one"] = Exact(p, ar, models["memory"], "joint")
    rare = []
    distances = []
    trace = []
    b = bank["memory"]
    fixed = moments(p)
    ref = Exact(p, ar, models["memory"])
    entries = []
    prob = []
    error = nll = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        pred["direct"] = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(pred["direct"] - y).max()),
            float(abs(b.v - np.stack([moments(z) for z in ref.p])).max()),
            float(abs(b.belief - ref.belief).max()),
        )
        assert q.rank(y) == q.rank(pred["direct"]) and error < 1e-10
        assert abs(b.k - ref.k) < 1e-10
        rare.append(possible(y, pred["zero"], pred["one"]))
        distances.append(distance(y, pred["zero"], pred["one"]))
        trace.append(b.k)
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    assert max(distances[:2]) < 1e-10
    out["distance"] = distances
    for name, index in (("different", 0), ("unattainable", 1)):
        selected = [r for r, v in zip(_rows, rare, strict=True) if v[index]]
        out[name] = q.a.summary(selected, tuple(entries[0][3])) if selected else None
    labels = pattern[3:23]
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
        mixed=evaluate(prob, labels),
        after_first=evaluate(prob[1:], labels[1:]),
        first_id=evaluate(prob[:1], labels[:1]),
        cause=int(labels[0]),
        nll=nll,
        retain=trace,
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
