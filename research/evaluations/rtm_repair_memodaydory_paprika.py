"""PAPRIKA. Pool discovered signed roles into a five-number sequential state."""

import json
import sys
from fractions import Fraction
from functools import lru_cache
from math import atanh, exp, fsum
from pathlib import Path

import rtm_repair_memodaydory_fennel as f

HIST = f.HIST
PRIORS = (Fraction(1, 3), Fraction(2, 3))
TRUE = tuple((x, y, x * y) for x, y in f.PAIRS)
EPS = 1e-12


@lru_cache(maxsize=512)
def rate(s):
    return float(Fraction(s))


def add(data, values, j, v):
    # Half log odds of the clean sign, after resolving the port polarity.
    values[data["roles"][j]] += (
        v * data["signs"][j] * atanh(2 * rate(data["rates"][j]) - 1)
    )


def initial(data, h):
    values = [0.0] * 5
    for j in range(3):
        add(data, values, j, h[j])
    return values


def update(data, prior, h, old):
    values = list(old)
    add(data, values, 3, h[3])
    p = rate(data["marker"])
    marker = p if h[4] == 1 else 1 - p
    q = float(prior)
    values[3] = q * marker / (q * marker + (1 - q) * (1 - marker))
    values[4] = float(h[3])
    return values


def conditional(data, state, j, command, truth):
    idx = 4 + j
    target = truth[data["roles"][idx]]
    acc = rate(data["rates"][idx])
    if j == data["port"]:
        aligned_u = state[4] * data["signs"][3]
        cell = data["linked"][int(command < 0)][int(aligned_u == target)]
        acc += state[3] * (rate(cell) - acc)
    return acc if data["signs"][idx] * target > 0 else 1 - acc


def masses(data, state):
    weights = [
        exp(fsum(t * c for t, c in zip(truth, state[:3], strict=True)))
        for truth in TRUE
    ]
    size = fsum(weights)
    base = [w / size for w in weights]
    out = [base]
    for j, command in f.ACTIONS:
        pos = [
            w * conditional(data, state, j, command, t)
            for w, t in zip(base, TRUE, strict=True)
        ]
        out.extend(([w - v for w, v in zip(base, pos, strict=True)], pos))
    return out


def pick(values):
    threshold = max(values) - EPS
    return next(i for i, x in enumerate(values) if x >= threshold)


def policy(data, state):
    m = masses(data, state)
    gains = [max(m[k]) + max(m[k + 1]) - float(f.COST) for k in range(1, 13, 2)]
    return [pick([max(m[0]), *gains]), pick(gains) + 1, *[pick(row) for row in m]]


def lock(data, q):
    if q not in PRIORS:
        raise ValueError("unexpected prior")
    opts = {k: [] for k in ("pooled", "blind", "unlinked", "fit")}
    for h in HIST:
        s = update(data, q, h, initial(data, h))
        for k, link in (("pooled", s[3]), ("blind", float(q)), ("unlinked", 0.0)):
            opts[k].append(policy(data, [*s[:3], link, s[4]]))
    for row in f.grid(f.rates(data), q):
        m = row["mass"]
        best = max(range(1, 7), key=lambda j: max(m[2 * j - 1]) + max(m[2 * j]))
        a, *ans = row["policy"]
        opts["fit"].append([a, best, *ans])
    return {
        "device": data["seed"],
        "q": str(q),
        "repeats": data["repeats"],
        "policies": opts,
    }


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [lock(d, q) for d in rows for q in PRIORS], sort_keys=True, allow_nan=False
        )
    )
