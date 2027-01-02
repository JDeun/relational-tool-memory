"""Collect discrete evidence and distill a finite controller, without any test examples."""

import random
from itertools import product

from rtm_migration_world498 import witness
from rtm_order_dp498 import ALL, MODES, PAIRS, actions, advance, branch, length, plan

OBS = ("RPc", "RPd", "R!", "RPs")
SCALE = 48


def sample_pair(rng, profile, h, shift):
    def nxt(i, sticky):
        if rng.randrange(100) < (85 if sticky else 15):
            return i
        return (i + rng.randrange(1, 4)) % 4

    first = nxt(h, not (profile & 1))
    second = nxt(first, (not (profile & 2)) != shift)
    return MODES[first] + MODES[second]


def collect(seed=494101001, n=SCALE):
    rng = random.Random(seed)
    journal = []
    for p, h, _ in product(range(4), range(4), range(n)):
        pair = sample_pair(rng, p, h, False)
        i = seed + 3 * len(journal)
        journal.append([p, *[witness(m, i + j) for j, m in enumerate(MODES[h] + pair)]])
    return journal


def fit(journal):
    # Unit prior mass is one half count. Use integers throughout conditioning.
    counts = {(p, h): [1] * 16 for p, h in product(range(4), range(-1, 4))}
    for p, old, a, b in journal:
        pos = 4 * OBS.index(a) + OBS.index(b)
        for h in (OBS.index(old), -1):
            counts[p, h][pos] += 2
    return {k: tuple(c) for k, c in counts.items()}


def holdout(rep):
    assert rep in (0, 1)
    seed = (494201001, 494301001)[rep]
    rng = random.Random(seed)
    items = []
    for p, h, cap, shift, lang in product(
        range(4), range(4), range(5, 9), (False, True), ("en", "ko")
    ):
        pair = sample_pair(rng, p, h, shift)
        i = seed + 3 * len(items)
        items.append((i, p, h, cap, shift, lang, pair))
    rng.shuffle(items)
    return items


def feature(stage, left, w, valid):
    total = sum(w)
    dist = [x / total for x in w]
    return (
        dist
        + [v * ((valid >> j) & 1) for j, v in enumerate(dist)]
        + [float(stage)]
        + [float(left == j) for j in range(1, 9)]
    )


def teach(priors):
    # All reachable decision points are generated only from calibration beliefs.
    seen = set()

    def visit(state):
        if state in seen:
            return
        seen.add(state)
        node, stage, left, w, valid = state
        q = plan(*state)
        yield (
            node,
            feature(stage, left, w, valid),
            q.index(max(q)),
            tuple((max(q) - s) / sum(w) for s in q),
        )
        for a in actions(node):
            visible = sorted(
                {
                    branch(node, a, pair[stage])[0]
                    for pair, weight in zip(PAIRS, w, strict=True)
                    if weight
                }
            )
            for trace in visible:
                rem = left - length(trace)
                if rem <= 0:
                    continue
                new, j, w2, v = advance(node, stage, a, trace, w, valid)
                if j < 2:
                    yield from visit((new, j, rem, w2, v))

    for w, cap in product(priors.values(), range(5, 9)):
        yield from visit(("start", 0, cap, w, ALL))
