"""Choose before either response whether waiting for it is worth a second round."""

import json

import numpy as np
import rtm_repair_memodaydory_garnetcrow as f

d, c, e = f.d, f.c, f.e
SEEDS = range(80101001, 80101009)


def select(wait, sim, seq):
    return e.Plan(
        np.where(wait, seq.first, sim.first),
        np.where(wait[:, None], seq.branches, sim.branches),
    )


def schedules(t):
    fast = e.grid(t)
    both = e.choose(fast, False)
    baseline = e.value(fast, both)
    off = np.zeros(len(t), bool)
    plans = {"sim": (off, both)}
    for rate, key in [(0.65, "choose"), (0.8, "optimistic"), (0.9, "instant")]:
        values = e.grid(t, rate=rate)
        seq = e.choose(values, True)
        wait = e.value(values, seq).round(12) > baseline.round(12)
        plans[key] = wait, select(wait, both, seq)
        if rate == 0.65:
            plans["serial"] = (~off, seq)
    return plans


def assess(dev, net, mat):
    s = d.posterior(c.prefix(dev), net)
    t = e.moments(s, mat)
    grid = e.grid(t)
    slow = e.grid(t, rate=0.65)
    plans = schedules(t)
    other = schedules(e.moments(e.factorize(s), mat))
    plans.update({"simple_" + k: other[k] for k in ("sim", "serial", "choose")})
    baseline = e.value(grid, plans["sim"][1])
    scores = {}
    stats = {}
    for k, (wait, plan) in plans.items():
        ledger = f.execute(dev, plan, np.where(wait, 0.65, 0.90))
        scores[k] = f.posterior(net, s, ledger) @ net.target
        gain = np.where(wait, e.value(slow, plan), e.value(grid, plan)) - baseline
        if k == "choose":
            assert gain.min() >= -2.0e-12
        stats[k] = [
            int(wait.sum()),
            int(abs(ledger[1]).sum()),
            int(abs(ledger[3]).sum()),
            round(float(gain.sum() * 1.82), 9),
        ]
    return {"scores": d.grade(dev, scores, "sim"), "stats": stats}


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    mat = e.matrix(net)
    return [assess(c.draw(rng, 128, i), net, mat) for i in range(c.NENV)]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
