"""Test storage versus the current read across two unseen interruptions."""

import json

import numpy as np
from rtm_repair_memodaydory_emberbirchchat import cuts, shift
from rtm_repair_memodaydory_riverfirtern import (
    Adjust,
    Blend,
    Exact,
    a,
    cell,
    classify,
    damage,
    design,
    duplicate,
    encode,
    evaluate,
    initial,
    m,
    moments,
    posterior,
    prepare,
    q,
    release,
    replay,
    schedule,
    score,
    sequence,
    snapshot,
    train,
    transfer,
    transition,
    variant,
    variants,
    votes,
    x,
)

SEEDS = range(316301001, 316301009)


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    assign=schedule,
    encoder=encode,
    step=cell,
    make=design,
    seq=sequence,
):
    pattern = assign(seed, k) if interrupt else shift(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {tag: Adjust(p, ar, models[tag], tag) for tag in ("cut", "adjust")}
    bank["external"] = Blend(p, ar, models["external"])
    ref = Exact(p, ar, models["joint"])
    fixed = moments(p)
    cases = variants()
    hidden = {key: np.zeros((9, 4)) for key in cases}
    entries = []
    prob = []
    distances = []
    history = []
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        features, pred["joint"], evidence, z, old = posterior(
            ref, row, mask, pack, encoder
        )
        prev = hidden["memory"]
        for tag, (mode, weight) in cases.items():
            pred[tag], hidden[tag] = step(features, hidden[tag], models[weight], mode)
        pred["past"], _ = step(features, prev, models["memory"], "blind")
        history.append(int(q.rank(pred["past"]) != q.rank(pred["off"])))
        y = pred["memory"]
        pred = {"memory": y, **pred}
        if t == 0:
            assert np.array_equal(y, pred["nostore"])
        distances.append(
            [float(abs(y - pred[key]).max()) for key in ("nostore", "off", "joint")]
        )
        ids = np.arange(8, -1, -1)
        rev = np.asarray(pack[2]).reshape(10, 2, 4)[:, ::-1].reshape(20, 4)
        twin = encoder(z[ids, ..., ::-1], old[ids], evidence, rev, mask)
        check, h = step(twin, prev[ids], models["memory"], "memory")
        error = max(
            error,
            float(abs(y - check).max()),
            float(abs(hidden["memory"][ids] - h).max()),
        )
        assert error < 1e-10 and abs(y.sum() - 1) < 1e-10 and y.min() > -1e-10
        prob.append(ref.belief)
        nll -= float(np.log(evidence))
        entries.append((row, mask, pack, pred, snapshot(ref, y, hidden["memory"])))
    error = max(error, duplicate(p, ar, entries, models, make, seq))
    out, rows = score([(logs, entries)], {key: (0, key) for key in entries[0][3]})
    out["distance"] = distances
    out["posthalf"] = q.a.summary(rows[10:], tuple(entries[0][3]))
    labels = pattern[3:23]
    out["history"] = history
    out["epochs"] = {
        tag: q.a.summary(rows[cut], tuple(entries[0][3]))
        for tag, cut in cuts(seed, k, interrupt, labels).items()
    }
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries, encoder, step)
    assert before == replay(
        ar, coef, models, False, entries, encoder, step
    ) and good == replay(clean, coef, models, True, entries)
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
