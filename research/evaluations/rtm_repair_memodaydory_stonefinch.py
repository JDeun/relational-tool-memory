"""Fit hidden transitions using verified synthetic writes, then repair one cause."""

import json
from functools import cache
from itertools import product
from math import exp, fsum, log
from random import Random

from rtm_repair_memodaydory_nightfinch import ACTIONS, HIDDEN, SIG, mean

SEEDS = range(41201001, 41201013)
GRID = list(product((0.125, 0.875), (0.25, 0.75), ((2, 3), (3, 2))))
TRAIN = ("force", "force", "mute", "invert")
PREFIX = ("ordinary", "force", "mute")
HIST = list(product(SIG, repeat=3))


def execute(rng, s, act, m, n):
    a, b = s
    bank = {-1: None, 1: None}
    addr = a if act == "ordinary" else 1
    value = b * addr
    if act == "mute":
        value = 0
    if act == "invert":
        value = -value
    bank[addr] = value
    if act != "ordinary":
        if bank[1] is None or bank[-1] is not None:
            raise ValueError("unverified destination")
        if bank[1] != {"force": b, "mute": 0, "invert": -b}[act]:
            raise ValueError("unverified response")
    return 1 if rng.random() < (8 + m * a * addr + n * bank[addr]) / 16 else -1


def record(rng, world):
    ra, rb, (m, n) = world
    a, b = rng.choice(HIDDEN)
    out = []
    for i, act in enumerate(TRAIN):
        if i:
            if rng.random() < ra:
                a = -a
            if rng.random() < rb:
                b = -b
        out.append(execute(rng, (a, b), act, m, n))
    return tuple(out)


@cache
def state(world, acts, ys):
    if not acts:
        return (0.25,) * 4
    ra, rb, (m, n) = world
    w = state(world, acts[:-1], ys[:-1])

    def prior(a, b):
        return fsum(
            u * (ra if x != a else 1 - ra) * (rb if y != b else 1 - rb)
            for (x, y), u in zip(HIDDEN, w, strict=True)
        )

    return tuple(
        prior(a, b) * (8 + ys[-1] * mean(a, b, m, n, acts[-1])) / 16 for a, b in HIDDEN
    )


def fit(samples):
    hist = {t: samples.count(t) for t in set(samples)}
    likelihood = [
        fsum(k * log(sum(state(w, TRAIN, z))) for z, k in hist.items()) for w in GRID
    ]
    mass = [exp(v - max(likelihood)) for v in likelihood]
    return tuple(a / fsum(mass) for a in mass)


@cache
def tensor(world, last=False):
    return {
        (h, a, z): state(
            world, (a,) if last else PREFIX + (a,), (z,) if last else h + (z,)
        )
        for h, a, z in product(HIST, ACTIONS, SIG)
    }


def blend(weights, last=False):
    tabs = [tensor(w, last) for w in GRID]
    return {
        key: tuple(
            fsum(w * x for w, x in zip(weights, col, strict=True))
            for col in zip(*(t[key] for t in tabs), strict=True)
        )
        for key in tabs[0]
    }


def guess(w):
    return tuple(1 if w[i] + w[3] > w[0] + w[3 - i] + 1e-14 else -1 for i in (2, 1))


def reward(w, g):
    return tuple(
        sum(u for u, s in zip(w, HIDDEN, strict=True) if s[k] == g[k]) for k in (0, 1)
    ) + (w[HIDDEN.index(g)],)


def pick(d):
    high = max(d.values())
    return next(a for a in ACTIONS if d[a] >= high - 1e-13)


def plan(tab, constant=False):
    choices = {}
    values = {}
    for h in HIST:
        values[h] = {}
        for a in ACTIONS:
            v = 0.0
            for z in SIG:
                key = h, a, z
                g = guess(tab[key])
                choices[key] = g
                v += sum(reward(tab[key], g)[:2])
            values[h][a] = v
    fixed = pick({a: fsum(values[h][a] for h in HIST) for a in ACTIONS})
    return {h: fixed if constant else pick(values[h]) for h in HIST}, choices


def run(tab, policy):
    action, guessing = policy
    totals = [0.0, 0.0, 0.0]
    loc = [0.0] * 4
    for h in HIST:
        a = action[h]
        for z in SIG:
            key = h, a, z
            w = tab[key]
            loc[ACTIONS.index(a)] += sum(w)
            for i, u in enumerate(reward(w, guessing[key])):
                totals[i] += u
    assert abs(sum(loc) - 1) < 1e-10
    return dict(
        A=totals[0],
        B=totals[1],
        single=sum(totals[:2]) / 2,
        pair=totals[2],
        **dict(zip(ACTIONS, loc, strict=True)),
    )


def edited(fitted, truth):
    action, pred = plan(fitted)
    gains = losses = new_policy = 0.0
    for h in HIST:
        dirty = (h[0], -h[1], h[2])
        actual = action[h]
        for z in SIG:
            key = (h, actual, z)

            def read(v, z=z, actual=actual):
                choice = (v, actual, z)
                return fitted[choice], pred[choice], action[v]

            first, clean, back, last = map(read, (dirty, h, dirty, h))
            assert first == back and clean == last
            for mass, s in zip(truth[key], HIDDEN, strict=True):
                new_policy += mass * (first[2] != clean[2])
                for i in (0, 1):
                    gains += mass * (first[1][i] != s[i] == clean[1][i]) / 2
                    losses += mass * (first[1][i] == s[i] != clean[1][i]) / 2
    return {"policy_change": new_policy, "fix": gains, "lost": losses}


def avg(rows):
    return {k: fsum(t[k] for t in rows) / len(rows) for k in rows[0]}


def study(seeds=SEEDS):
    rows = []
    uniform = plan(blend((0.125,) * 8))
    for j, w in enumerate(GRID):
        truth = tensor(w)
        raw = []
        for seed in seeds:
            rng = Random(seed + j * 100)
            raw.append([record(rng, w) for _ in range(512)])
        row = {
            "world": w,
            "oracle": run(truth, plan(truth)),
            "uniform": run(truth, uniform),
        }
        for n in (32, 512):
            runs = []
            for data in raw:
                posterior = fit(data[:n])
                fitted = blend(posterior)
                runs.append(
                    {
                        "smart": run(truth, plan(fitted)),
                        "fixed": run(truth, plan(fitted, True)),
                        "last": run(truth, plan(blend(posterior, True))),
                        "edits": edited(fitted, truth),
                    }
                )
            row[str(n)] = {k: avg([t[k] for t in runs]) for k in runs[0]}
        rows.append(row)
    diffs = {}
    for k in ("single", "pair", "A", "B"):
        gaps = [v["512"]["smart"][k] - v["512"]["fixed"][k] for v in rows]
        diffs[k] = {
            "wins": sum(t > 1e-11 for t in gaps),
            "leave": (sum(gaps) - max(gaps)) / 7,
        }
    return {"rows": rows, "margin": diffs}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
