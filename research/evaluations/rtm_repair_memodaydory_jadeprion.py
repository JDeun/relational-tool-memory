"""Test a revised command with fixed allocations and fair recourse."""

import json

import numpy as np
import rtm_repair_memodaydory_mistlark as e

c, d = e.c, e.d
SEEDS = range(82101001, 82101009)


def optimize(t, task, p=0.60, goal="pair"):
    a = e.grid(t, task, goal)
    b = e.grid(t, (task + 1) % 3, goal)
    ids = e.first(a, b, p)
    return ids, a, b


def plans(t, simple, old, changed):
    new = (old + 1) % 3
    ids, a, b = optimize(t, old)
    current = e.select(a, b, changed)
    base = e.arg(e.values(a))
    uniform, u1, u2 = optimize(t, old, goal="uniform")
    cause, r1, r2 = optimize(t, old, goal="cause")
    independent, j1, j2 = optimize(simple, old)
    blind = 0.4 * a + 0.6 * b
    rates = e.grid(t, old, timing=c.DUE[new[:, 0]])
    task = e.grid(t, new, timing=c.DUE[old[:, 0]])
    choices = {
        "stale": e.second(a, base),
        "repair": e.second(current, base),
        "rate": e.second(e.select(a, rates, changed), base),
        "task": e.second(e.select(a, task, changed), base),
        "mix": e.second(current, ids),
        "low": e.second(current, e.first(a, b, 0.2)),
        "high": e.second(current, e.first(a, b, 0.9)),
        "uniform": e.second(e.select(u1, u2, changed), uniform),
        "cause": e.second(e.select(r1, r2, changed), cause),
        "independent": e.second(e.select(j1, j2, changed), independent),
        "blind": e.second(blind, e.arg(e.values(blind))),
    }
    return current, choices


def assess(dev, net, kernels):
    s = d.posterior(net, dev.history)
    q, changed = c.command(dev, 0.60)
    g, options = plans(*(e.moments(s, k) for k in kernels), dev.task, changed)
    out = {}
    stats = {}
    for name, plan in options.items():
        ledger = e.execute(dev, plan, q)
        i, y, j, z, _ = ledger
        if name == "stale":
            first = i, y
            second = j
            start = e.score(g, plan)
        if name in ("repair", "rate", "task"):
            assert np.array_equal(first, (i, y)) and np.array_equal(
                second[~changed], j[~changed]
            )
        if name == "repair":
            assert (e.score(g, plan) + 1.0e-11 >= start).all()
        out[name] = d.read(net, s, ledger) @ net.target
        stats[name] = [
            int(v.sum()) for v in (abs(y), abs(z), i != first[0], j != second)
        ] + [round(float((e.score(g, plan) - start).sum() * 1.84), 8)]
    truth, side, reading = c.query(dev, q)
    correct = {
        k: (c.infer(c.take(p, q), side, reading) == truth).all(2)
        for k, p in out.items()
    }
    revised = {k: int(v[changed].sum()) for k, v in correct.items()}
    return {
        "scores": c.grade(dev, q, out, "stale"),
        "revised": revised,
        "count": int(changed.sum()),
        "stats": stats,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    kernels = [e.kernel(net, m) for m in ("all", "independent")]
    return [assess(c.draw(rng, 128, i), net, kernels) for i in range(8)]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
