"""Compare executed pairs under a common decision budget and uncertain delivery."""

import json

import numpy as np
import rtm_repair_memodaydory_nacreowl as e
from rtm_repair_memodaydory_otterfinch import sign

d, c, h, m = e.d, e.c, e.h, e.m
SEEDS = range(79901001, 79901013)
CONTROLS = ("fixed", "cause", "independent", "sim")


def fixed(n, i, j):
    return e.Plan(np.full(n, i), np.full((n, 3), j))


def mix(rng, n=24):
    devs = [c.draw(rng, n, i) for i in range(10)]
    w = h.World(
        *(np.concatenate(z) for z in zip(*(dev.w for dev in devs), strict=True))
    )
    return c.Device(w, np.concatenate([t.deadline for t in devs]))


def execute(dev, plan, rate):
    i, branches = plan
    y = c.execute(dev, i)
    j = branches[np.arange(len(i)), 1 + y]
    assert (i // 2 != j // 2).all()
    z = c.execute(dev, j, rate)
    return i, y, j, z


def posterior(net, s, ledger):
    i, y, j, z = ledger
    return d.norm(
        s * (1 + y[:, None] * net.probe.T[i]) * (1 + z[:, None] * net.probe.T[j])
    )


def tune(net, rng):
    dev = mix(rng)
    s = d.posterior(c.prefix(dev), net)
    pred = {}
    for i, j in zip(e.I, e.J, strict=True):
        if i < j:
            ledger = execute(dev, fixed(len(s), i, j), 0.90)
            pred[int(i), int(j)] = posterior(net, s, ledger) @ net.target
    score = d.grade(dev, pred, next(iter(pred)))
    return max(score, key=lambda k: score[k][2])


def plans(t, approx, chosen):
    out = {
        "fixed": (fixed(len(t), *chosen), 0.90),
        "fixed_late": (fixed(len(t), *chosen), 0.65),
    }
    for key, goal, data in (
        ("pair", "pair", t),
        ("cause", "cause", t),
        ("independent", "pair", approx),
    ):
        g = e.grid(data, goal)
        out[key] = (e.choose(g, True), 0.90)
        out["sim" if key == "pair" else key + "_sim"] = (e.choose(g, False), 0.90)
        out[key + "_late"] = (e.choose(e.grid(data, goal, 0.65), True), 0.65)
    return out


def assess(dev, net, mat, chosen):
    s = d.posterior(c.prefix(dev), net)
    t = e.moments(s, mat)
    options = plans(t, e.moments(e.factorize(s), mat), chosen)
    grid = {rate: e.grid(t, rate=rate) for rate in (0.90, 0.65)}
    expected = {k: e.value(grid[r], q) for k, (q, r) in options.items()}
    scores = {}
    stats = {}
    base = options["sim"][0]
    for name, (q, rate) in options.items():
        ledger = execute(dev, q, rate)
        i, y, j, z = ledger
        scores[name] = posterior(net, s, ledger) @ net.target
        other = (np.minimum(i, j) != np.minimum(base.first, base.branches[:, 0])) | (
            np.maximum(i, j) != np.maximum(base.first, base.branches[:, 0])
        )
        changed = np.ptp(q.branches, axis=1) > 0
        stats[name] = [
            int(t.sum()) for t in (abs(y), abs(z), abs(y * z), other, changed)
        ] + [round(float((expected[name] - expected["sim"]).sum() * 0.91 * 2), 9)]
    return {"scores": d.grade(dev, scores, "pair"), "stats": stats}


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    mat = e.matrix(net)
    chosen = tune(net, rng)
    return {
        "chosen": chosen,
        "env": [assess(c.draw(rng, 80, i), net, mat, chosen) for i in range(c.NENV)],
    }


def report(rows, k):
    delta = [
        [v["scores"]["pair"][2] - v["scores"][k][2] for v in row["env"]] for row in rows
    ]
    per = list(map(sum, zip(*delta, strict=True)))
    return {
        "test": sign(list(map(sum, delta)))[:4],
        "margin": sum(per) - max(per),
        "diff": per,
    }


def study(seeds=SEEDS):
    rows = [trial(seed) for seed in seeds]
    return {"rows": rows, "tests": {k: report(rows, k) for k in CONTROLS}}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
