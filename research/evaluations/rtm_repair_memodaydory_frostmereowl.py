"""Intervene on otherwise equivalent requests using an information proxy."""

import json

import numpy as np
from rtm_repair_memodaydory_willowcoastrobin import (
    MASS,
    SIDES,
    Exact,
    Mix,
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
    replay,
    schedule,
    score,
    train,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(306901001, 306901009)


def entropy(p):
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


def gain(w, scale, lag, last, bit):
    s = np.array([2 * int(bit) - 1, last[-1], last[-2]])
    rho = 0.16 + np.vstack(
        [
            scale * SIDES[:, None] * [1.0, -1.0],
            np.repeat(lag * np.r_[s, -s][:, None], 2, 1),
        ]
    )
    p = (1 - rho) / 2
    return entropy((p * w).sum()) - (w * entropy(p)).sum()


def choose(b, ref, bits, tag, random):
    top = b.v[:, 0].sum(1)
    sign = b.v[:, 3].sum(1)
    w = np.stack([top + sign, top - sign], 1) * 0.5
    assert np.max(abs(w - ref.p.sum((2, 3)))) < 1e-10
    w = (1 - b.fade) * w + b.fade * MASS[:, None] * w.sum(0)

    def values(w):
        return np.array([gain(w, b.scale, b.lag, b.last, x) for x in bits[:2]])

    g = values(w)
    zero = w.copy()
    zero[[3, 6]] = zero[[3, 6]].mean(0)
    assert np.ptp(values(zero)) < 1e-12
    choices = {
        "memory": q.rank(g),
        "least": q.rank(-g),
        "lex": 0,
        "repeat": int(2 * int(bits[0]) - 1 != b.last[-1]),
        "random": int(random),
    }
    return choices[tag], int(np.ptp(g) > 1e-12)


def collect(seed, k, kind, interrupt, coef, flips, models, tag, rand):
    pattern = schedule(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {
        tag: Mix(p, ar, models["memory"], tag)
        for tag in ("memory", "erase", "reset", "readout")
    }
    decisions = np.zeros(3, int)
    b = bank["memory"]
    fixed = moments(p)
    ref = Exact(p, ar, models["memory"])
    entries = []
    prob = []
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, dup = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        if dup and i == 0 and t < 19:
            assert np.array_equal(pred[0], pred[1]) and event[3][0] != event[3][1]
            i, nonzero = choose(b, ref, event[3], tag, rand[t])
            decisions += np.array([1, nonzero, i])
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
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    return ar, logs, entries, error, prob, decisions, nll


def run(seed, k, kind, interrupt, coef, flips, models):
    tags = ("memory", "lex", "least", "random", "repeat")
    rand = a.stream(seed, 144, k).integers(2, size=20)
    paths = [
        collect(seed, k, kind, interrupt, coef, flips, models, tag, rand)
        for tag in tags
    ]
    ar, _, entries, _, prob, _, nll = paths[0]
    routes = {name: (0, name) for name in entries[0][3]}
    diverged = []
    for j, tag in enumerate(tags[1:], 1):
        routes[tag] = (j, "memory")
        for u, v in zip(entries, paths[j][2], strict=True):
            if u[0][2] != v[0][2]:
                assert {u[0][2], v[0][2]} == {0, 1}
                diverged.append(1)
                break
            assert u[4] == v[4]
        else:
            diverged.append(0)
    out, _ = score([(r[1], r[2]) for r in paths], routes)
    labels = schedule(seed, k)[3:23]
    for j, tag in enumerate(tags[1:], 1):
        out[tag] = evaluate(paths[j][4], labels)
    error = max(v[3] for v in paths)
    out.update(decisions=[v[5].tolist() for v in paths], diverged=diverged)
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
