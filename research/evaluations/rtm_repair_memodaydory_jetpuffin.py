"""Borrow a maintenance population or its observation channel independently."""

import json

import numpy as np
import rtm_repair_memodaydory_flashpetrel as f
from rtm_repair_memodaydory_flashpetrel import o

SEEDS = range(54001001, 54001033)
PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))


def source(rng):
    i = int(rng.integers(4))
    prev = o.make(rng, i)
    p, _e = o.make(rng, (i + int(rng.integers(1, 4))) % 4)
    # A replacement reader interchanges its weak and strong measurements.
    return prev, (
        p,
        np.where(prev[1] > 0.134, 0.035, 0.27) + rng.uniform(-0.01, 0.01, 4),
    )


def data(rng, n, which):
    old, new = source(rng)
    cases = old, new
    j, k = PAIRS[which]
    active = cases[j][0], cases[k][1]
    return o.calibrate(rng, old, 192), o.calibrate(rng, active, n), active


def fit(y):
    e = o.estimate(y)
    return o.em(o.likelihood(y, e), False), e


def evidence(old, now):
    history = fit(old)
    scores = []
    for y, test in ((now[::2], now[1::2]), (now[1::2], now[::2])):
        pairs = (history, fit(y))
        scores.append(
            [
                np.log(o.likelihood(test, pairs[k][1]) @ pairs[j][0]).sum()
                for j, k in PAIRS
            ]
        )
    return np.sum(scores, axis=0)


def weights(score, scale=1, whole=False):
    s = score * scale
    if whole:
        s = np.where([True, False, False, True], s, -np.inf)
    return o.normalize(np.exp(s - s.max()))


def models(old, now):
    score = evidence(old, now)
    choices = (fit(old), fit(now))
    opts = [(choices[j][0], choices[k][1]) for j, k in PAIRS]
    components = [o.tables([(1.0, p, e)]) for p, e in opts]
    gates = {
        "half": np.array([0.5, 0, 0, 0.5]),
        "whole": weights(score, whole=True),
        "whole_soft": weights(score, 0.5, True),
        "split": weights(score),
        "split_soft": weights(score, 0.5),
    }
    arms = {k: o.tables(law) for k, law in o.laws(now).items()}
    arms.update(keep=components[0], pool=o.tables([(1.0, *fit(np.vstack((old, now))))]))
    for key, w in gates.items():
        arms[key] = mix(components, w)
    return arms, components, gates, score


def mix(components, w):
    return tuple(
        sum(s * t[i] for s, t in zip(w, components, strict=True)) for i in (0, 1)
    )


def assess(arms, true, ids):
    plans = {k: f.allocate(f.gains(t)[1], ids) for k, t in arms.items()}
    ref = plans["joint"]
    plans["oracle"] = f.allocate(f.gains(true)[1], ids)
    ret = {}
    for k, t in {**arms, "oracle": true}.items():
        changes = f.effects(f.decisions(t), true)
        ret[k] = np.column_stack(
            (
                f.measure(changes, ids, plans[k]),
                f.measure(changes, ids, ref)[:, 0],
                np.mean(plans[k] != ref, axis=(1, 2)),
            )
        )
    return ret


def one(rng, n, which):
    old, now, law = data(rng, n, which)
    arms, _, gates, _ = models(old, now)
    true = o.tables([(1.0, *law)])
    ids = f.draw(rng, true)
    return {
        "arms": {k: a.round(10).tolist() for k, a in assess(arms, true, ids).items()},
        "gates": {k: v.round(10).tolist() for k, v in gates.items()},
    }


def study(seeds=SEEDS):
    def trial(s):
        rng = np.random.default_rng(s)
        return [[one(rng, n, i) for i in range(4)] for n in (16, 48)]

    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
