"""Generate expression traces from the visible inputs and observed examples.

A program is stored by its extension over exactly this batch. Constants and
concatenations are inferred from demonstrations, never from held-out replies.
"""

import re
from collections import defaultdict
from functools import lru_cache
from math import exp

LIMIT = 96
SPLITS = (" ", "-", ",", ".", "/", ":", "_", "@", "(", ")", ";", "|")
TOKENS = (r"\d+", r"[A-Za-z]+", r"[A-Z]+", r"\w+", r"\S+")


def get(parts, i):
    return parts[i] if -len(parts) <= i < len(parts) else ""


@lru_cache(maxsize=30000)
def edits(a, b):
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    # Bit-vector dynamic programming for the exact Levenshtein distance.
    masks = defaultdict(int)
    for i, c in enumerate(a):
        masks[c] |= 1 << i
    pos, neg, score, bit = -1, 0, len(a), 1 << (len(a) - 1)
    for c in b:
        eq = masks[c]
        d = (((eq & pos) + pos) ^ pos) | eq
        plus = neg | ~(d | pos)
        minus = pos & d
        score += int(bool(plus & bit)) - int(bool(minus & bit))
        h = (plus << 1) | 1
        z = eq | neg
        pos = (minus << 1) | ~(z | h)
        neg = h & z
    return score


def agree(a, b):
    return 1 - edits(a, b) / max(1, len(a), len(b))


def atoms(rows):
    outputs = {}

    def put(v, c):
        if any(v) and c < outputs.get(v, 1e9):
            outputs[v] = c

    for values in zip(*rows, strict=True):
        # All operations apply uniformly to the column.
        put(values, 0.25)
        for fn in (str.lower, str.upper, str.strip, str.title, str.capitalize):
            put(tuple(map(fn, values)), 1.0)
        put(tuple(str(len(v)) for v in values), 1.2)
        for count in range(1, 9):
            cost = 1.55 + 0.08 * count
            put(tuple(v[:count] for v in values), cost)
            put(tuple(v[-count:] for v in values), cost)
            put(tuple(v[count:] for v in values), cost + 0.12)
            put(tuple(v[:-count] for v in values), cost + 0.12)
        for pattern in TOKENS:
            pieces = [re.findall(pattern, v) for v in values]
            put(tuple("".join(parts) for parts in pieces), 1.5)
            for i in (0, -1, 1, -2, 2):
                part = tuple(get(items, i) for items in pieces)
                put(part, 1.2 + 0.15 * abs(i))
                put(tuple(v[:1] for v in part), 2.05)
                for fn in (str.lower, str.upper):
                    put(tuple(map(fn, part)), 2.25)
        for sep in SPLITS:
            if not any(sep in v for v in values):
                continue
            for replacement in ("", " ", "-", "/", "_"):
                put(tuple(v.replace(sep, replacement) for v in values), 1.65)
            pieces = [v.split(sep) for v in values]
            for i in (0, -1, 1, 2):
                part = tuple(get(items, i) for items in pieces)
                put(part, 1.15 + 0.10 * abs(i))
                put(tuple(v.strip() for v in part), 1.48)
            for side in (0, 1):
                put(tuple(sep.join(v[side:] if side else v[:-1]) for v in pieces), 1.7)
                put(
                    tuple(
                        sep.join(v[side:] if side else v[:-1]).strip() for v in pieces
                    ),
                    1.9,
                )
        # Rule inferred on the presence of a delimiter.
        put(tuple("".join(x for x in v if not x.isdigit()) for v in values), 1.4)
        put(tuple("".join(x for x in v if x.isalnum()) for v in values), 1.4)
    return outputs


def literal(s):
    return 0.0 if not s else 1.25 + 0.38 * len(s)


def concat(v, t):
    return tuple(a + b for a, b in zip(v, t, strict=True))


def build(rows, known, primitive):
    """One- and two-fragment programs, including data-dependent affixes."""
    bank = dict(primitive)

    def put(v, c):
        if c < bank.get(v, 1e9):
            bank[v] = c

    for index, goal in known:
        put((goal,) * len(rows), 2.8 + literal(goal))
        # Keep cheap alternatives for each distinct span of the observed value.
        hits = defaultdict(list)
        for v, c in primitive.items():
            part = v[index]
            if not part:
                continue
            start = goal.find(part)
            while start != -1:
                end = start + len(part)
                hits[start, end].append((v, c))
                start = goal.find(part, start + 1)
        spans = []
        for (i, j), opts in hits.items():
            for v, c in sorted(opts, key=lambda p: p[1])[:5]:
                spans.append((i, j, v, c))
                if i or j < len(goal):
                    put(
                        tuple(goal[:i] + s + goal[j:] for s in v),
                        c + literal(goal[:i]) + literal(goal[j:]),
                    )
        # Bound the same join work for every method and observation.
        spans.sort(key=lambda r: r[3] - 0.15 * (r[1] - r[0]))
        for i, j, v, c in spans[:32]:
            for s, t, w, d in spans[:32]:
                if j > s or i + len(goal) - t > 10 or s - j > 10:
                    continue
                cost = (
                    c
                    + d
                    + 0.4
                    + literal(goal[:i])
                    + literal(goal[j:s])
                    + literal(goal[t:])
                )
                put(
                    tuple(
                        goal[:i] + a + goal[j:s] + b + goal[t:]
                        for a, b in zip(v, w, strict=True)
                    ),
                    cost,
                )
    return bank


def enumerate_rules(rows, observed, primitive, latest=None):
    pairs = list(enumerate(observed))
    if latest is not None:
        pairs.append(latest)
    bank = build(rows, pairs, primitive)

    def key(item):
        out, cost = item
        exact = sum(out[i] == y for i, y in enumerate(observed))
        authority = latest is not None and out[latest[0]] == latest[1]
        return (-int(authority), -exact, cost)

    front = sorted(bank.items(), key=key)[: LIMIT * 3]
    ranked = []
    for out, cost in front:
        score = (
            sum(
                2.4 * (out[i] == y) + 3.5 * agree(out[i], y)
                for i, y in enumerate(observed)
            )
            - 1.15 * cost
        )
        if latest is not None:
            actual = out[latest[0]]
            score += 20.0 * (actual == latest[1]) + 4.0 * agree(actual, latest[1])
        ranked.append((score, out))
    ranked.sort(key=lambda item: -item[0])
    if latest is not None and any(out[latest[0]] == latest[1] for _, out in ranked):
        ranked = [v for v in ranked if v[1][latest[0]] == latest[1]]
    best = ranked[:LIMIT]
    return tuple(v for _, v in best), tuple(s for s, _ in best), len(bank)


def likelihood(scores):
    top = max(scores)
    return [exp(max(-80.0, v - top)) for v in scores]


def nearby(rows, observed, latest=None):
    support = list(enumerate(observed))
    if latest is not None:
        support.append(latest)

    def similarity(x, y):
        return sum(agree(a, b) for a, b in zip(x, y, strict=True))

    return tuple(
        max(support, key=lambda v: similarity(rows[v[0]], target))[1]
        for target in rows[-2:]
    )
