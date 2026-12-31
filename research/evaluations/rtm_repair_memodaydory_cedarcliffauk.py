"""Reselect after certifying the source before the fifth request."""

import json

import numpy as np
from rtm_repair_memodaydory_goldsandpipit import (
    Exact,
    Mix,
    a,
    classify,
    counts,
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
    services,
    transfer,
    transition,
    votes,
    x,
)
from rtm_repair_memodaydory_riverfirtern import cell, posterior
from rtm_repair_memodaydory_russetgladewren import design, pick
from rtm_repair_memodaydory_russetgladewren import train as base_train

SEEDS = range(318701001, 318701009)


def train(first, coef, n=8):
    return base_train(first, coef, n)


def update(hidden, row, mask, pack, ref, models):
    f, check, *_ = posterior(ref, row, mask, pack)
    for j, mode in enumerate(("memory", "late")):
        _, hidden[j] = cell(f, hidden[j], models["neural"], mode)
    return check


def rebuild(ar, verified, coef, models, entries):
    p = initial(ar, coef, verified)
    b = Mix(p, ar, models["memory"], "memory")
    ref = Exact(p, ar, models["memory"])
    hidden = np.zeros((2, 9, 4))
    for row, mask, pack, *_ in entries:
        y = b.see(row, mask, pack)
        check = update(hidden, row, mask, pack, ref, models)
        assert abs(check - y).max() < 1e-10 and q.rank(y) == q.rank(check)
    return b, ref, hidden


def decide(b, ref, hidden, flag, event, pre, masks, models):
    features, instant = design(b, ref, hidden, flag, event, pre, masks)
    policy = pick(models["coef"], features, instant)
    mark = (
        hidden.tobytes(),
        ref.p.tobytes(),
        b.v.tobytes(),
        tuple(b.last),
        tuple(ref.history),
        tuple(v.tobytes() for v in features.values()),
        tuple(float(features[k] @ w + instant) for k, w in models["coef"].items()),
        float(features["nostore"] @ models["coef"]["memory"] + instant),
    )
    return policy, instant, mark


def collect(seed, k, kind, interrupt, coef, flips, models, arm):
    turn, horizon = 4, 7
    hidden = np.zeros((2, 9, 4))
    audit = []
    events = release(
        seed, k, kind, interrupt, x.truth(seed, k), seed, schedule(seed, k), audit
    )
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    b = Mix(p, ar, models["memory"], "memory")
    ref = Exact(p, ar, models["memory"])
    fixed = moments(p)
    clean = [(u, y ^ int(f), bit) for (u, y, bit), f in zip(ar, flips, strict=True)]
    entries = []
    prob = []
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _dup = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        if t == turn:

            def decision(state, event=event, pre=pre, masks=masks):
                return decide(*state, k % 2, event, pre, masks, models)

            before = decision((b, ref, hidden))
            raw = b
            edited = decision(rebuild(clean, True, coef, models, entries))
            assert before == decision(rebuild(ar, False, coef, models, entries))
            b, ref, hidden = rebuild(clean, True, coef, models, entries)
            assert edited == decision((b, ref, hidden))
            policy, instant, mark = edited
            policy = dict(policy, hold=before[0]["memory"])
            i = arm * 2
        elif turn < t <= turn + horizon:
            i = 0
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        y = b.see(row, mask, pack)
        f, check, *_ = posterior(ref, row, mask, pack)
        if t < turn:
            for j, mode in enumerate(("memory", "late")):
                _, hidden[j] = cell(f, hidden[j], models["neural"], mode)
        _y0, fixed, _, _ = transition(fixed, row, mask, pack)
        stale = raw.see(row, mask, pack) if t >= turn else y
        answers = {"memory": y, "direct": check, "old": stale}
        error = max(
            error,
            float(abs(check - y).max()),
            float(abs(b.v - np.stack([moments(z) for z in ref.p])).max()),
            float(abs(b.belief - ref.belief).max()),
        )
        assert error < 1e-10 and q.rank(y) == q.rank(check)
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, answers, b.snap(y)))
    return (
        ar,
        logs,
        entries,
        error,
        prob,
        nll,
        before,
        audit[4:],
        policy,
        mark,
        instant,
    )


def run(seed, k, kind, interrupt, coef, flips, models):
    paths = [
        collect(seed, k, kind, interrupt, coef, flips, models, i) for i in range(2)
    ]
    u, v = paths
    assert u[8:] == v[8:] and [e[4] for e in u[2][:4]] == [e[4] for e in v[2][:4]]
    assert u[6] == v[6]
    assert [p[2][4][0][2] for p in paths] == [0, 2]
    choices = u[8]
    best = choices.get("memory", 0)
    ar, _, entries, _, prob, nll, *_ = paths[best]
    error = max(p[3] for p in paths)
    routes = {key: (best, key) for key in entries[0][3]}
    routes.update({key: (idx, "memory") for key, idx in choices.items()})
    routes.update(zero=(0, "memory"), other=(1, "memory"))
    routes["old"] = (choices["hold"], "old")
    out, rows = score([(p[1], p[2]) for p in paths], routes)
    c = counts(rows, paths, 4, 7, True)
    labels = schedule(seed, k)[3:23]
    out.update(
        counts=c,
        previous=u[6][0],
        choices=choices,
        gap=u[10],
        now=q.a.summary(rows[4:5], tuple(routes)),
        active=q.a.summary(rows[5:12], tuple(routes)),
        window=q.a.summary(rows[4:12], tuple(routes)),
    )
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    for path in paths:
        trail = path[2]
        verified = replay(clean, coef, models, True, trail)
        orig = replay(ar, coef, models, False, trail)
        assert verified == replay(clean, coef, models, True, trail)
        assert orig == replay(ar, coef, models, False, trail)
        assert [e[4] for e in trail] == orig[:4] + verified[4:]
        assert [e[3]["old"].tobytes() for e in trail] == [z[1] for z in orig]
    good = replay(clean, coef, models, True, entries)
    original = replay(ar, coef, models, False, entries)
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(original, good, strict=True)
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

    def batch(start):
        return [
            run(seed, k, kind, inter, fit[1], flips, models)
            for seed, k, kind, inter, flips in services(start)
        ]

    dev = batch(first + 80000)
    test = batch(first)
    return {
        "version": a.version(),
        "dev": [z["window"] for z in dev],
        "batches": [test[j : j + 8] for j in range(0, 64, 8)],
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "ranker": {k: w.tolist() for k, w in models["coef"].items()},
        "weights": {k: models[k].tolist() for k in ("memory", "neural")},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
