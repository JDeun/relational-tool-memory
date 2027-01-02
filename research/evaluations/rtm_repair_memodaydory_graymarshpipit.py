"""Check signed routing under cause switches and impaired observations."""

import json

import numpy as np
from rtm_repair_memodaydory_coppergroveauk import (
    Blend,
    Exact,
    Full,
    Pooled,
    Raw,
    Signed,
    a,
    audit,
    breakdown,
    classify,
    damage,
    development,
    evaluate,
    initial,
    m,
    moments,
    prepare,
    q,
    release,
    replay,
    schedule,
    score,
    train,
    transfer,
    transition,
    variant,
    votes,
    width,
    x,
)
from rtm_repair_memodaydory_emberbirchchat import cuts, shift

SEEDS = range(314701001, 314701009)


def run(seed, k, kind, interrupt, coef, flips, models, threshold=0.0, assign=schedule):
    pattern = assign(seed, k) if interrupt else shift(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    w = models["memory"]
    bank = {
        "memory": Signed(p, ar, w),
        "joint": Exact(p, ar, w, "joint"),
        "cut": Exact(p, ar, w, "cut"),
        "reverse": Signed(p, ar, w, -1.0),
        "off": Signed(p, ar, w, 0.0),
        "raw": Raw(p, ar, models["raw"]),
        "noscale": Signed(p, ar, w, normalize=False),
        "nobypass": Signed(p, ar, w, bypass=0.0),
        "pooled": Pooled(p, ar, models["pooled"]),
        "addition": Full(p, ar, models["addition"], "addition"),
        "late": Full(p, ar, models["late"], "late"),
        "uncertainty": Full(p, ar, models["uncertainty"], "uncertainty"),
        "adjust": Exact(p, ar, models["adjust"], "adjust"),
        "external": Blend(p, ar, models["external"]),
    }
    near = []
    trace = []
    b = bank["memory"]
    fixed = moments(p)
    ref = Full(p, ar, w)
    entries = []
    prob = []
    error = nll = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        near.append(width(pred[i]) <= threshold)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        pred["direct"] = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(b.h - ref.h).max()),
            float(abs(b.fade - ref.fade).max()),
            float(abs(ref.p - b.distribution()).max()),
            float(abs(y - pred["direct"]).max()),
        )
        assert error < 1e-10 and q.rank(y) == q.rank(pred["direct"])
        trace.append(
            [
                float(np.max(abs(b.relation))),
                float(np.ptp(b.fade)),
                float(abs(b.fade - bank["off"].fade).max()),
                float(abs(b.h - bank["off"].h).max()),
            ]
        )
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    out["strips"] = breakdown(entries, near)
    if k == 0:
        out["numeric"] = audit(p, ar, entries, models)
    labels = pattern[3:23]
    out["epochs"] = {
        tag: q.a.summary(_rows[cut], tuple(entries[0][3]))
        for tag, cut in cuts(seed, k, interrupt, labels).items()
    }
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
        local=trace,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    threshold = development(first + 70000, fit[1])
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
                threshold,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "threshold": threshold,
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
