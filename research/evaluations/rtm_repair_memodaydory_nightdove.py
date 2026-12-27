"""Controlled register writes and one-step predictions under unseen dynamics."""

import json
from collections import Counter
from itertools import product
from math import fsum
from random import Random

import rtm_repair_memodaydory_blackwing as b

SEEDS = range(39901001, 39901009)
WORLDS = list(product((0.375, 0.625), (-0.5, 0.5), ((1 / 12, 11 / 12), (0.2, 0.8))))
IJ = list(product((0, 1), repeat=2))


def flip(r, p=0.5):
    return int(r.random() < p)


def apply(bank, address, value):
    before = bank.copy()
    bank[address] = value
    changed = [i for i, (x, y) in enumerate(zip(before, bank, strict=True)) if x != y]
    if len(changed) != 1 or bank[changed[0]] != value:
        raise ValueError("missing or ambiguous write")
    return changed[0]


def draw(r, q):
    i, j, n = flip(r), flip(r), flip(r)
    return i, j, i ^ n, j ^ n ^ flip(r, 1 - q)


def probe(r, q):
    i, j, u, v = draw(r, q)
    bank = [None, None]
    first = apply(bank, i, "first")
    apply(bank, 1 - i, "next")
    last = apply(bank, j, "last")
    return 1 ^ (first ^ last ^ u ^ v)


def audit(r, world):
    p, k, q = world
    s = flip(r, p)
    hist = 0
    for t in range(4):
        if t:
            s = flip(r, p + (s - p) * k)
        hist = 2 * hist + probe(r, q[s])
    return hist, s


def train(r, world):
    h = Counter(audit(r, world)[0] for _ in range(128))
    return b.fit([h[i] for i in range(16)], (1, 1, 1))


def forecast(weights):
    laws = b.laws((1,) * 4)
    prob = [
        fsum(a * dist[i] for a, dist in zip(weights, laws, strict=True))
        for i in range(32)
    ]
    return [prob[i + 1] / (prob[i] + prob[i + 1]) for i in range(0, 32, 2)] + [
        fsum(prob[1::2])
    ]


def observe(r, q, direction):
    i, j, u, v = draw(r, q)
    values = [flip(r) for _ in range(3)]
    bank = [None, None]
    for addr, value in zip((i, 1 - i, j), values, strict=True):
        bank[addr] = value
    reading = tuple(
        p if a ^ flip(r, 1 - p) else 1 - p
        for a, p in zip(values, (0.875, 0.875, 0.625), strict=True)
    )
    tags = (u, v, i ^ flip(r, 0.375), j ^ flip(r, 0.375))
    return (tags, reading), bank[direction]


def posterior(tags, q):
    u, v, f, t = tags
    weight = [
        (q if (u ^ i) == (v ^ j) else 1 - q)
        * (5 if f == i else 3)
        * (5 if t == j else 3)
        for i, j in IJ
    ]
    return tuple(a / sum(weight) for a in weight)


def mix(m, z, p):
    a, b, c = z
    s0 = (m[0] + m[2]) * c + m[1] * a + m[3] * b
    s1 = (m[1] + m[3]) * c + m[0] * b + m[2] * a
    return (s0, s1), (1 - p) * s0 + p * s1


def answer(x):
    return int(x > 0.5 + 1e-12)


def trace(obs, p, h, tbl):
    tags, z = obs
    q = tbl[h]
    w = posterior(tags, q)
    state, pred = mix(w, z, p)
    return q, w, state, pred, answer(pred)


def choices(obs, p, h, tbl, uncal):
    dirty = h ^ 4
    stages = [trace(obs, p, a, tbl) for a in (dirty, h, dirty, h)]
    assert stages[:2] == stages[2:]
    changed = [int(a != v) for a, v in zip(stages[0], stages[1], strict=True)]
    q, m, _, score, y = stages[1]
    tags, z = obs
    u, v = m[2] + m[3], m[1] + m[3]
    marg = ((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v)
    single = tuple(int(i == m.index(max(m))) for i in range(4))
    exact = fsum(
        w * ((1 - p) * z[2 if not j else i] + p * z[2 if j else 1 - i])
        for w, (i, j) in zip(m, IJ, strict=True)
    )
    assert abs(score - exact) < 1e-12
    results = {
        "memory": y,
        "exact": answer(exact),
        "dirty": stages[0][-1],
        "marginal": answer(mix(marg, z, p)[1]),
        "hard": answer(mix(single, z, p)[1]),
    }
    for name, s in (
        ("uncal", uncal[h]),
        ("ignore", tbl[16]),
        ("source", 0.5),
        ("reverse", 1 - q),
    ):
        results[name] = answer(mix(posterior(tags, s), z, p)[1])
    return results, changed


def run(r, world, tbl, uncal, forced):
    p, k, q = world
    counts = {}
    edits = [0] * 5
    for _ in range(128):
        h, s = audit(r, world)
        final = 1 - s if forced else flip(r, p + (s - p) * k)
        g = flip(r)
        confidence = 0.875 if g ^ flip(r, 0.125) else 0.125
        both = Counter()
        for _ in range(2):
            obs, target = observe(r, q[final], g)
            preds, delta = choices(obs, confidence, h, tbl, uncal)
            edits = [a + c for a, c in zip(edits, delta, strict=True)]
            ref = int(preds["memory"] == target)
            for name, value in preds.items():
                row = counts.setdefault(
                    name, Counter(hit=0, pair=0, pos=0, neg=0, fixed=0, lost=0)
                )
                hit = int(value == target)
                both[name] += hit
                row["hit"] += hit
                row["pos" if g else "neg"] += hit
                row["fixed"] += int(ref > hit)
                row["lost"] += int(ref < hit)
        for name, row in counts.items():
            row["pair"] += int(both[name] == 2)
    return counts, edits


def summary(data):
    arms = {}
    for name in data[0]:
        allrows = [r[name] for r in data]
        group = {k: sum(t[k] for t in allrows) for k in allrows[0]}
        for k in ("hit", "pair"):
            gaps = [r["memory"][k] - r[name][k] for r in data]
            group["leave_" + k] = sum(gaps) - max(gaps)
        arms[name] = group
    ref = arms["memory"]
    passed = all(
        all(ref[k] > a[k] for k in ("hit", "pair", "pos", "neg"))
        and min(a["leave_hit"], a["leave_pair"]) > 0
        for n, a in arms.items()
        if n != "memory"
    )
    return {"arms": arms, "passed": passed, "environments": data}


def study(seeds=SEEDS):
    uncal = forecast([1 / 16] * 16)
    out = {}
    streams = {(i, s): Random(s + 100 * i) for i in range(8) for s in seeds}
    tables = {k: forecast(train(r, WORLDS[k[0]])) for k, r in streams.items()}
    for forced in (False, True):
        rows = []
        flips = [0] * 5
        for i, world in enumerate(WORLDS):
            results = {}
            for seed in seeds:
                stats, changed = run(
                    streams[i, seed], world, tables[i, seed], uncal, forced
                )
                flips = [a + b for a, b in zip(flips, changed, strict=True)]
                for name, counts in stats.items():
                    results.setdefault(name, Counter()).update(counts)
            rows.append(results)
        out["forced" if forced else "natural"] = dict(summary(rows), edits=flips)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
