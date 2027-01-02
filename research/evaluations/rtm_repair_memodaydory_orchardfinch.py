"""A revised command can change the next probe without changing the first."""

import json

import numpy as np
import rtm_repair_memodaydory_garnetcrow as f

d, c, e = f.d, f.c, f.e
SEEDS = range(80301001, 80301009)


def aware(t, task):
    weights = np.eye(3)[task].reshape(-1, 1, 1, 12) / 4
    return e.grid(t, weights=weights)


def second(grid, ids):
    return e.Plan(ids, e.arg(grid[np.arange(len(ids)), :, ids, :]))


def assess(dev, net, mat):
    s = d.posterior(c.prefix(dev), net)
    t = e.moments(s, mat)
    task = dev.w.task
    changed = dev._replace(w=dev.w._replace(task=(task + 1) % 3))
    old = e.choose(aware(t, task), True)
    current = aware(t, changed.w.task)
    plans = {
        "old": old,
        "repair": second(current, old.first),
        "uniform": e.choose(e.grid(t), True),
        "early": e.choose(current, True),
    }
    scores = {}
    stats = {}
    for key, plan in plans.items():
        ledger = f.execute(dev, plan, 0.90)
        scores[key] = f.posterior(net, s, ledger) @ net.target
        if key == "old":
            base = ledger
        if key == "repair":
            assert np.array_equal(base[:2], ledger[:2])
        diff = e.value(current, plan) - e.value(current, old)
        if key in ("early", "repair"):
            assert diff.min() >= -3.0e-12
        stats[key] = [
            int((base[0] != ledger[0]).sum()),
            int((base[2] != ledger[2]).sum()),
            round(float(diff.sum() * 1.82), 9),
        ]
    return {
        "scores": d.grade(changed, scores, "old"),
        "initial": d.grade(dev, {k: scores[k] for k in ("old", "uniform")}, "uniform"),
        "stats": stats,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    mat = e.matrix(net)
    return [assess(c.draw(rng, 128, i), net, mat) for i in range(c.NENV)]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
