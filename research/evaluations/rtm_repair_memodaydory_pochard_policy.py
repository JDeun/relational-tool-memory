"""POCHARD. Infer natural source R from an inspection S with a learned channel."""

from math import isfinite

COST = 1 / 64
TOL = 1e-12
PASSIVE = (6 / 16, 10 / 16)
COMMAND = (2 / 16, 14 / 16)
POSITIVE = (1 / 16, 15 / 16)


def valid(x):
    x = float(x)
    if not isfinite(x) or not 0 <= x <= 1:
        raise ValueError("expected a probability")
    return x


def channel(pairs):
    """P(S=1|R=r). Keep both directions, without imposing symmetric error."""
    counts = [0, 0]
    plus = [0, 0]
    for r, s in pairs:
        if r not in (0, 1) or s not in (0, 1):
            raise ValueError("invalid pair")
        counts[r] += 1
        plus[r] += s
    if counts != [16, 16] or any(x == 0 or x == 16 for x in plus):
        raise ValueError("incomplete study or impossible response")
    return tuple(v / 16 for v in plus)


def drift(rows):
    if len(rows) != 16 or any(a not in (0, 1) or b not in (0, 1) for a, b in rows):
        raise ValueError("bad drift audit")
    return sum(a != b for a, b in rows) / 16


def weighted(values, q):
    a, b = values
    return (1 - q) * a + q * b


def posterior(q, bit, law):
    lo, hi = map(valid, law)
    q = valid(q)
    if bit not in (0, 1):
        raise ValueError("nonbinary response")
    if not bit:
        lo, hi = 1 - lo, 1 - hi
    m = weighted((lo, hi), q)
    if not m:
        raise ValueError("impossible response")
    return q * hi / m


def outcomes(parts):
    a, b, off, on = parts
    return weighted((off, on), a), weighted((off, on), b)


def observe(parts, q, law, action, bit):
    if action == 0:
        return parts, q
    if action == 1:
        return parts, posterior(q, bit, law)
    if action not in (2, 3):
        raise ValueError("unknown check")
    i = action - 2
    return parts[:i] + (posterior(parts[i], bit, COMMAND),) + parts[i + 1 :], q


def value(parts, q, law, action):
    """Optimal binary hit rate minus cost for a single observation."""
    if action == 0:
        v = weighted(outcomes(parts), q)
        return max(v, 1 - v)
    if action not in (1, 2, 3):
        raise ValueError("action")
    p = weighted(law, q) if action == 1 else weighted(COMMAND, parts[action - 2])
    net = -COST
    for bit, weight in enumerate((1 - p, p)):
        if weight:
            changed, post = observe(parts, q, law, action, bit)
            v = weighted(outcomes(changed), post)
            net += weight * max(v, 1 - v)
    return net


def choose(parts, q, law, kind="internal"):
    parts = tuple(map(valid, parts))
    q = valid(q)
    law = tuple(map(valid, law))
    if kind == "stop":
        return 0
    if kind == "alwaysS":
        return 1
    start = {"alwaysCmd": 2, "alwaysBest": 1}.get(kind, 0)
    if start == 0 and (parts[2] > 0.5) == (parts[3] > 0.5):
        return 0
    options = [(act, value(parts, q, law, act)) for act in range(start, 4)]
    best = max(v for _, v in options)
    return next(k for k, v in options if best - v <= TOL)
