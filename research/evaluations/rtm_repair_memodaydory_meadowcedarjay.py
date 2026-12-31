"""Different observation cells, measured separately at intervention and later."""

import json

import numpy as np
from rtm_repair_memodaydory_goldsandpipit import (
    a,
    choose,
    classify,
    collect,
    counts,
    evaluate,
    m,
    q,
    replay,
    schedule,
    score,
    screen,
    services,
)
from rtm_repair_memodaydory_goldsandpipit import (
    damage as _damage,
)
from rtm_repair_memodaydory_goldsandpipit import (
    train as fitmix,
)
from rtm_repair_memodaydory_goldsandpipit import (
    variant as _variant,
)

SEEDS = range(318301001, 318301009)
damage, variant, train = _damage, _variant, fitmix


def run(seed, k, kind, interrupt, coef, flips, models, turn=8, horizon=7):
    paths = [
        collect(
            seed, k, kind, interrupt, coef, flips, models, turn, horizon, i, True, True
        )
        for i in range(2)
    ]
    main, alt = paths
    ar, _, entries, error, prob, nll, eligible, _ = main
    assert (
        eligible
        and alt[6]
        and [e[4] for e in entries[:turn]] == [e[4] for e in alt[2][:turn]]
    )
    error = max(error, alt[3])
    assert [p[2][turn][0][2] for p in paths] == [0, 2]
    routes = {key: (0, key) for key in entries[0][3]}
    routes.update(zero=(0, "memory"), other=(1, "memory"))
    out, rows = score([(p[1], p[2]) for p in paths], routes)
    out.update(now=q.a.summary(rows[turn : turn + 1], tuple(routes)))
    labels = schedule(seed, k)[3:23]
    out.update(
        counts=counts(rows, paths, turn, horizon, eligible),
        active=q.a.summary(rows[turn + 1 : turn + 1 + horizon], tuple(routes)),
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


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    grid = screen(first + 70000, fit[1], models, True)
    winner = choose(grid)
    turn, h = winner["turn"], winner["h"]

    def batch(start):
        return [
            run(seed, k, kind, inter, fit[1], flips, models, turn, h)
            for seed, k, kind, inter, flips in services(start)
        ]

    dev = batch(first + 80000)
    test = batch(first)
    return {
        "version": a.version(),
        "grid": grid,
        "choice": [turn, h],
        "dev": [z["counts"] for z in dev],
        "batches": [test[j : j + 8] for j in range(0, 64, 8)],
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
