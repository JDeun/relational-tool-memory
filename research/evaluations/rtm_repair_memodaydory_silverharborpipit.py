"""Downstream probability loss and validation-only trust in each selector."""

import json

import numpy as np
from rtm_repair_memodaydory_goldsandpipit import (
    a,
    classify,
    counts,
    evaluate,
    m,
    q,
    replay,
    schedule,
    score,
    services,
)
from rtm_repair_memodaydory_riverfirtern import train as neural
from rtm_repair_memodaydory_russetgladewren import collect, ranker

SEEDS = range(319101001, 319101009)

GRID = (0.0, 0.25, 1.0)


def choose(ledger):
    return {
        key: max(
            GRID, key=lambda a: (lines[GRID.index(a)][0], -lines[GRID.index(a)][1], -a)
        )
        for key, lines in ledger.items()
    }


def run(seed, k, kind, interrupt, coef, flips, models, fit=False, dev=False):
    paths = [
        collect(seed, k, kind, interrupt, coef, flips, models, i, fit) for i in range(2)
    ]
    u, v = paths
    assert u[8:] == v[8:] and [e[4] for e in u[2][:4]] == [e[4] for e in v[2][:4]]
    assert all(np.array_equal(u[6][key], v[6][key]) for key in u[6])
    assert [p[2][4][0][2] for p in paths] == [0, 2]
    choices = u[8]
    if dev:
        choices = {
            f"{k}_{j}": int(u[10] + factor * (u[6][k] @ w) > 1e-12)
            for k, w in models["coef"].items()
            for j, factor in enumerate(GRID)
        }
        assert all(choices[f"{k}_2"] == u[8][k] for k in models["coef"])
    best = choices.get("memory", 0)
    ar, _, entries, _, prob, nll, *_ = paths[best]
    error = max(p[3] for p in paths)
    routes = {key: (best, key) for key in entries[0][3]}
    routes.update({key: (idx, "memory") for key, idx in choices.items()})
    routes.update(zero=(0, "memory"), other=(1, "memory"))
    out, rows = score([(p[1], p[2]) for p in paths], routes)
    c = counts(rows, paths, 4, 7, True)
    if fit:
        losses = q.a.summary(rows[5:12], tuple(routes))["diag"]
        return u[6], (losses["brier_zero"] - losses["brier_other"]) / 2e9
    if dev:
        summary = q.a.summary(rows[4:12], tuple(routes))
        return {
            k: [summary["scores"][k][2], summary["diag"]["brier_" + k]] for k in choices
        }
    labels = schedule(seed, k)[3:23]
    out.update(
        counts=c,
        choices=choices,
        gap=u[10],
        now=q.a.summary(rows[4:5], tuple(routes)),
        active=q.a.summary(rows[5:12], tuple(routes)),
        window=q.a.summary(rows[4:12], tuple(routes)),
    )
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
    )
    return out


def train(first, coef, n=8):
    heads, curves = neural(first, coef, n)
    models = {"memory": heads["joint"], "neural": heads["memory"]}
    samples = [
        run(seed, k, kind, inter, coef, flips, models, True)
        for seed, k, kind, inter, flips in services(first + 10000, n)
    ]
    models["coef"], curves["targets"] = ranker(samples)
    val = [
        run(seed, k, kind, inter, coef, flips, models, dev=True)
        for seed, k, kind, inter, flips in services(first + 20000, n)
    ]
    ledger = {
        k: [np.sum([t[f"{k}_{j}"] for t in val], axis=0).tolist() for j in range(3)]
        for k in models["coef"]
    }
    scales = choose(ledger)
    curves.update(
        ledger=ledger,
        scales=scales,
        unscaled={k: w.tolist() for k, w in models["coef"].items()},
    )
    models["coef"] = {k: scales[k] * w for k, w in models["coef"].items()}
    return models, curves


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
