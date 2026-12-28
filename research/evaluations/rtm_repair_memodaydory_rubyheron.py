"""Compare rankings of frozen rules from one training log with on-policy outcomes."""

import json

import numpy as np
import rtm_repair_memodaydory_twilightauk as gate
import torch
from rtm_repair_memodaydory_nightbuntingfinch import score

world, g, b, z, core, e = gate.world, gate.g, gate.b, gate.z, gate.core, gate.e
SEEDS = range(125301001, 125301005)


def rank(x):
    return (x[:, None] > x).sum(1) + 0.5 * (x[:, None] == x).sum(1)


def corr(x, y):
    a, b = rank(x), rank(y)
    return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) * np.ptp(b) > 0 else None


def race(sys, par, old, blocks, fixed):
    net, rho, k = sys[3:6]
    pre = core.setup(net)
    rules = np.array(gate.GRID)
    n = len(rules)
    long = gate.posterior(old, par)
    recent = [gate.UNIFORM] * n
    acc = np.zeros((n, 2))
    hits = np.zeros((n, 3), int)
    gain = np.zeros(n)
    for dev, obs, ev, *_ in blocks:
        view = core.prepare(pre, ev)
        first = g.evidence(net, k, ev, obs)
        choice = np.column_stack((np.zeros(n), acc + rules[:, 1:3])).round(11).argmax(1)
        cache = {}
        records = {}
        updated = []
        for i, idx in enumerate(choice):
            alpha = rules[i, 3]
            p = (gate.UNIFORM, long, recent[i])[idx]
            key = (p.tobytes(), alpha)
            if key not in cache:
                tab = e.live.predict(p[None], rho, obs, par, True)
                chan = core.Channel(pre, view, (1 - alpha) / 16 + alpha * tab)
                j = ev.j if fixed else b.t.choose(ev, chan.score(dev.task, ev))
                sig = j.tobytes()
                if sig not in records:
                    rec = z.execute(dev, ev, j)
                    like = g.evidence(net, k, rec, obs)
                    records[sig] = rec, like, gate.posterior(like, par)
                rec, like, posterior = records[sig]
                count = score(dev, chan.update(rec))[0]
                cache[key] = (count, like, posterior)
            count, like, posterior = cache[key]
            legs = (long, recent[i])
            a, d = gate.ratios(first, legs, par), gate.ratios(like, legs, par)
            gain[i] += np.r_[0.0, gate.gained(a, d, alpha)][idx]
            hits[i] += count
            acc[i] = rules[i, 0] * acc[i] + gate.gained(a, d)
            updated.append(posterior)
        recent = updated
    return gain, hits


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sys, D = e.live.prepare(seed, rng)
    par, seq = world.train(sys, D, rng, rate, True)
    train = [race(sys, par, old, blocks, True) for old, _, blocks in seq]
    gain, hits = (np.sum(a, axis=0) for a in zip(*train))
    choices = [int(gain.argmax()), int(hits[:, 2].argmax())]
    net, _rho, k, wires = sys[3:]
    scores = []
    for path in world.paths():
        past, notes, blocks = world.draw(rng, wires, path, rate, False)
        old = g.evidence(net, k, past, notes)
        scores.append([race(sys, par, old, blocks, f)[1] for f in (True, False)])
    outcome = np.array(scores)
    total = outcome.sum(0)
    ranks = [[corr(x, y[:, 2]) for y in total] for x in (gain.round(10), hits[:, 2])]
    return {
        "choices": choices,
        "rank": ranks,
        "levels": [
            len(np.unique(v))
            for v in (gain.round(10), hits[:, 2], total[0, :, 2], total[1, :, 2])
        ],
        "rows": outcome[:, :, choices, :].tolist(),
        "train": [gain.tolist(), hits[:, 2].tolist()],
        "joint": total[:, :, 2].tolist(),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, world.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
