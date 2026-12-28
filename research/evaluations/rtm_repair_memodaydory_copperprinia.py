"""Select bidirectional probes by their expected value to the answer."""

import json

import numpy as np
import rtm_repair_memodaydory_sandtern as e

p, f, d, c = e.p, e.f, e.d, e.c
SEEDS = range(86301001, 86301033)


def pairs(rates):
    a, b = rates[:, ::2], rates[:, 1::2]
    return np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], -1)


def entropy(v):
    return -(v * np.log(v)).sum(-1)


def choose(table, probs, w, mode):
    z = w[:, None, None] * probs
    info = entropy(z.sum(0)) - w @ entropy(probs)
    if mode == "info":
        return int(info.round(13).argmax())
    assert mode == "decision"
    scores = f.value(table, z.reshape(3, -1).T).reshape(6, 4).sum(1)
    mask = scores.round(13) == scores.round(13).max()
    return int(np.where(mask, info, -1.0).argmax())


def path(table, rates, bank, method):
    q = pairs(rates)
    count = np.zeros(6, int)
    w = f.PRIOR.copy()
    upper = abs(table).sum(1)
    states = []
    for idx in range(24):
        j = idx % 6 if method == "cycle" else choose(table, q, w, method)
        n = count[j]
        val = int(bank[n, 2 * j]) * 2 + int(bank[n, 2 * j + 1])
        count[j] += 1
        w = w * q[:, j, val]
        w /= w.sum()
        states.append([2 * (idx + 1), w, float(w @ upper - f.value(table, w))])
    return states


def options(states):
    return {
        "full": states[-1],
        "short": states[7],
        "bound": next(
            (v for v in states if v[0] >= 12 and v[2] <= 0.00015), states[-1]
        ),
    }


def assess(rng, models, table, mode):
    rates = p.h.maps(models[0]).reshape(3, 12)
    bank = e.reference(rng, mode)
    plans = {}
    for method in ("cycle", "info", "decision", "single"):
        seq = (
            e.path(table, rates, bank, "decision")[1::2]
            if method == "single"
            else path(table, rates, bank, method)
        )
        plans.update({method + "_" + k: v for k, v in options(seq).items()})
    ep = p.draw(rng, 256, mode)
    rec = p.log(ep)
    s = d.posterior(models[0], rec.hist)
    v, prob = e.evaluate(models, s, rec)
    stats = {}
    forecasts = {}
    for key, (n, w, gap) in plans.items():
        forecasts[key] = e.average(w, v, prob)
        truth = p.TRUTH[mode]
        stats[key] = [
            n,
            int(n < 48 and truth >= 0 and w.argmax() != truth),
            int(n < 48),
            round(gap, 9),
        ]
    return {
        "scores": c.grade(ep.dev, ep.dev.task, forecasts, "cycle_full"),
        "stats": stats,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = p.train(rng)
    models = p.hypotheses(net)
    table = f.make(models, f.design(rng, net))[0]
    return [assess(rng, models, table, m) for m in range(8)]


def study(seeds=SEEDS):
    return e.report([trial(seed) for seed in seeds], seeds, e.PRIMARY)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
