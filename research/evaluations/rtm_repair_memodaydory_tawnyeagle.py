"""Infer the source-jump prior and sensor reuse without cause labels."""

import json
from functools import cache
from random import Random

import numpy as np
import rtm_repair_memodaydory_sunquail as s

SEEDS = range(47301001, 47301004)
LAWS = {
    "match": (0.875, 0.0),
    "inverse": (0.125, 0.0),
    "neutral": (0.5, 0.0),
    "repeat": (0.875, 1.0),
}
PAIR = np.array(s.PAIRS)


def draw(rng, law):
    q, p = law
    replace = rng.random() < p
    cause = rng.random() < q
    tau = rng.choice(s.TAU)
    x = list(rng.choice(s.PAIRS))
    f = rng.choice(s.S)

    def noise():
        return 1 if rng.randrange(4) else -1

    rows = []
    checks = []
    for t in range(1, 8):
        if t > 1:
            for j in (0, 1):
                if rng.randrange(8) == 0:
                    x[j] *= -1
        if t == tau:
            if cause:
                x = [-v for v in x]
            else:
                f = -f
        if t == 7:
            break
        u = rng.choice(s.PAIRS)
        y = tuple(a * b * f * noise() for a, b in zip(x, u, strict=True))
        rows.append((*u, *y))
        if t in (2, 5, 6):
            checks.append(checks[-1] if t == 6 and replace else f * noise())
    return rows, checks, x, int(cause), tau


def sample(rng, law, n):
    return tuple(map(np.asarray, zip(*(draw(rng, law) for _ in range(n)), strict=True)))


def fit(c):
    q = 0.5 + float((c[:, 0] * (c[:, 1] + c[:, 2])).mean())
    p = (4 * float((c[:, 1] * c[:, 2]).mean()) - 1) / 3
    return max(0.0, min(q, 1.0)), max(0.0, min(p, 1.0))


def infer(rng, law, n=512):
    return fit(sample(rng, law, n)[1])


@cache
def probes(c, law):
    q, p = law
    u, v, w = c
    pos = src = z = 0.0
    for a, b in s.PAIRS:
        first = 3 if a == u else 1
        last = 3 if b == v else 1
        same = 4 * int(v == w)
        r = (
            (q if a == b else 1 - q)
            * first
            * last
            * ((1 - p) * (3 if b == w else 1) + p * same)
        )
        z += r
        pos += r * (b == 1)
        src += r * (a == b)
    if z == 0:
        return probes(c, (q, 0.0))
    return pos / z, src / z


def calibrate(c, law):
    return np.array([probes(tuple(row), law) for row in c])


def normalize(rows):
    return rows[:, :, :2] * rows[:, :, 2:]


@cache
def history(log):
    masses = [s.mass(log, t) for t in s.TAU]
    scores = [sum(x) for x in masses]
    joint = s.plus(masses)
    return [v / sum(joint) for v in joint], s.TAU[scores.index(max(scores))]


def compute(rows):
    u = normalize(rows)
    joint, when = zip(*(history(tuple(map(tuple, r))) for r in u), strict=True)
    return np.array(joint), np.array(when)


def sign(score):
    return np.where(score >= 0, 1, -1)


def read(pr, post):
    f = post[:, 0:1]
    state = pr * f + pr[:, ::-1] * (1 - f)
    return sign((pr @ PAIR) * (2 * f - 1)), state


def flip(c):
    new = c.copy()
    new[:, 0] *= -1
    return new


def test(observed, models, neutral):
    rows, c, target, cause, tau = observed
    joint, time = compute(rows)
    last = normalize(rows)[:, -1]

    def evaluate(law):
        post = calibrate(c, law)
        y, m = read(joint, post)
        past = calibrate(flip(c), law)
        before, old = read(joint, past)
        assert np.array_equal(calibrate(flip(flip(c)), law), post)
        return y, {
            "cause": int(((post[:, 1] >= 0.5) == cause).sum()),
            "time": int((time == tau).sum()),
            "state": int((np.abs(m - old).max(1) > 1e-12).sum()),
            "changed": int((y != before).sum()),
            "belief": int((np.abs(post[:, 1] - past[:, 1]) > 1e-12).sum()),
            "before": int((before == target).sum()),
        }

    preds = {k: evaluate(law) for k, law in models.items()}
    if neutral:
        assert preds["truth"][1]["state"] == preds["truth"][1]["changed"] == 0
    preds["last"] = (sign(last * (2 * calibrate(c, models["site"])[:, 0:1] - 1)), {})
    ref = preds["fixed"][0] == target
    out = {}
    for key, (y, row) in preds.items():
        good = y == target
        out[key] = dict(
            **row,
            single=int(good.sum()),
            pair=int(good.all(1).sum()),
            fix=int((good & ~ref).sum()),
            lost=int((~good & ref).sum()),
        )
    return out


def trial(seed):
    rng = Random(seed)
    old = infer(rng, LAWS["match"])
    env = {}
    for e, law in LAWS.items():
        fitlaw = infer(rng, law)
        d = sample(rng, law, 512)
        models = {
            "fixed": old,
            "site": fitlaw,
            "truth": law,
            "reverse": (1 - old[0], old[1]),
            "ignore": (0.5, 0.0),
        }
        env[e] = {"learned": fitlaw, "metrics": test(d, models, e == "neutral")}
    return {"seed": seed, "old": old, "env": env}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
