"""Policy consumes evidence only. Parity observations restrict possible causes."""

from functools import lru_cache
from math import log2


def laws(independent):
    # Represent a causal hypothesis as eight effects, one for each possible x.
    out = []
    for i in range(16 if independent else 4):
        if independent:
            row = [0, 0] + [(i >> k) & 1 for k in range(4)] + [1, 1]
        else:
            row = [(x >> (1 if i & (1 << (x % 2)) else 2)) % 2 for x in range(8)]
        out.append(tuple(row))
    return tuple(out)


def available(x, records, independent=False):
    if type(x) is not int or x not in (2, 3, 4, 5) or type(independent) is not bool:
        raise ValueError("Invalid target or hypothesis class")
    used = {}
    for u, s, y in records:
        if (
            any(type(k) is not int for k in (u, s, y))
            or u not in range(8)
            or s not in (0, 1)
            or y not in (0, 1)
        ):
            raise ValueError("Malformed observation")
        if (u, s) in used or (u == x and s == 1):
            raise ValueError("Duplicate or revealed answer")
        used[u, s] = y
    pairs = tuple(
        (u, used[u, 0] ^ used[u, 1])
        for u in range(8)
        if (u, 0) in used and (u, 1) in used
    )
    return candidates(independent, pairs), used.get((x, 0))


@lru_cache(maxsize=256)
def candidates(independent, pairs):
    support = tuple(h for h in laws(independent) if all(h[u] == v for u, v in pairs))
    if not support:
        raise ValueError("No surviving cause")
    return support


def entropy(m, n):
    return -sum(v / n * log2(v / n) for v in (m, n - m) if v)


def select(x, past):
    support, y = available(x, past)
    if y is None:
        raise ValueError("Missing anchor")

    def uncertainty(u):
        loss = 0.0
        for bit in (0, 1):
            group = [h[x] ^ y for h in support if h[u] == bit]
            if group:
                loss += len(group) * entropy(sum(group), len(group))
        return loss / len(support)

    # Equal-budget tests. Ties go to the smaller input ID.
    return min((x ^ 6, x ^ 7), key=lambda u: (uncertainty(u), u))


def infer(x, records, independent=False):
    h, y = available(x, records, independent)
    if y is None:
        return "?"
    hits = sum(row[x] ^ y for row in h)
    if 2 * hits == len(h):
        return "?"
    if hits not in (0, len(h)):
        raise ArithmeticError("Expected a degenerate or symmetric posterior")
    return str(int(hits > 0))


def replay(x, history, probe, arm):
    if arm not in ("same", "other", "noAnchor", "onlyOne", "unstructured", "active"):
        raise ValueError("Unknown arm")
    u, s, v = probe[-1]
    if u not in (x ^ 6, x ^ 7) or s != 1 or len(probe) != 2 or probe[0][:2] != (u, 0):
        raise ValueError("Expected a distinct paired intervention")

    def observe(rows):
        evidence = tuple(
            (i, k, r)
            for i, k, r in rows
            if not (
                (arm == "noAnchor" and i == x)
                or (arm == "onlyOne" and i != x and k == 0)
            )
        )
        return infer(x, evidence, arm == "unstructured")

    without = history + probe[:1]
    return "".join(
        observe(rows)
        for rows in (
            history,
            history + probe,
            without + ((u, 1, 1 - v),),
            without,
            without + probe[-1:],
        )
    )
