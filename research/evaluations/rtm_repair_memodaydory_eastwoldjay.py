"""Test the gain from diagnostics with source uncertainty retained."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarbankgull as e
from rtm_repair_memodaydory_cedarbankgull import a, m

SEEDS = range(180101001, 180101005)


def score(w, u, log, model, coef):
    rows = a.h.channel(w, coef, "memory")
    branches = np.array(list(a.j.v.branches(rows)))
    prior = branches.mean(0)
    total = np.zeros((3, len(u)))
    base = np.zeros_like(total)
    for mode, p in enumerate(a.j.source(log, model[1])):
        for delta in range(-2, 3):
            view = a.f.View(
                None, np.full(len(u), delta), np.full(len(u), 2 + mode * delta), p, u
            )
            x, y = a.f.channels(view, model[2])
            after = branches[:, 0, :, :, None] * x + branches[:, 1, :, :, None] * y
            before = prior[0, :, :, None] * x + prior[1, :, :, None] * y
            total += 0.25 * after.max(3).sum(0)
            base += 0.5 * before.max(2)
    assert np.min(total - base) > -1e-12
    return total, base


def gate(tab, neutral=False):
    def choose(w, u, log, model, coef):
        total, base = score(w, u, log, model, coef)
        q = m.policy(tab)(w, u, log, model, coef) if neutral else m.b.pick(total)
        gain = (total - base)[q, np.arange(len(u))]
        return np.where(gain <= 1e-12, 3, q)

    return choose


def trial(seed, k, trained, tab, n=2048):
    data, ctx = a.event(seed, k, n, trained, gate(tab))
    pred, err = a.controls(ctx, trained, 0, a.vote(*data, 0))
    info = {"route": a.a.counts(ctx[1])}
    for key, rule in [
        ("always", a.j.policy("memory")),
        ("neutral", gate(tab, True)),
        ("blind", e.gate(tab)),
        ("random", "random"),
    ]:
        other, ref = a.event(seed, k, n, trained, rule)
        pred[key] = a.vote(*other, 0)
        if key == "always":
            mask = ctx[1] != ref[1]
            assert (ctx[1][mask] == 3).all()
            assert (pred["memory"][~mask] == pred[key][~mask]).all()
            info["skipped"] = [
                int(mask.sum()),
                int((pred[key] != pred["memory"]).sum()),
            ]
        if key in ("neutral", "blind"):
            info[key] = a.a.counts(ref[1])
    return a.c.report(ctx[3], pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    table = m.compile_table(trained[1][2])
    return [
        table.tolist(),
        [trial(seed + 100 * k, k, trained, table) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
