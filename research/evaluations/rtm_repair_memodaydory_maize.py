"""MAIZE. An exact envelope of single-question values for an unknown group."""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_rice as r

GROUPS = tuple(tuple(int(2 * x) for x in law) for law in r.w.LAWS)
ROOT = (1,) * len(GROUPS)
SCALE = 2 * r.DEN


def evidence(w, a, d):
    if not 0 <= a < 6 or d not in (-1, 1):
        raise ValueError("invalid intervention")
    return tuple(
        p * (8 + d * (g[a] if a < 3 else 2 - g[a - 3]))
        for p, g in zip(w, GROUPS, strict=True)
    )


def moments(w):
    return (2 * sum(w),) + tuple(
        sum(p * g[i] for p, g in zip(w, GROUPS, strict=True)) for i in range(3)
    )


def policy(w):
    den, *nums = moments(w)
    return r.policy(tuple(Q(x, den) for x in nums))


def forms(h, v):
    """Commit to stop, or a wire and two answers, before seeing the response."""
    base, arms = r.setup(h, v)
    yield max(base), 0, 0, 0
    for arm in arms:
        for i, j in product(range(4), repeat=2):
            c = tuple(y - x for x, y in zip(arm[i], arm[j], strict=True))
            yield base[i] + c[0] - sum(base) // 64, *c[1:]


def keep(rows):
    """Remove only actions dominated on the convex hull. Ties can be dropped for value."""
    by_group = {}
    for f in sorted(rows):
        pay = tuple(r.linear((2, *g), f) for g in GROUPS)
        by_group[pay] = f
    return tuple(
        sorted(
            f
            for pay, f in by_group.items()
            if not any(
                other != pay and all(a >= b for a, b in zip(other, pay, strict=True))
                for other in by_group
            )
        )
    )


@cache
def envelope():
    return Counter(keep(forms(h, v)) for h, v in r.QUESTIONS)


def terminal(w):
    """Unnormalized optimal one-question net reward times SCALE."""
    p = moments(w)
    return sum(
        n * max(r.linear(f, p) for f in options) for options, n in envelope().items()
    )


def audit():
    paths = 0
    seen = set()
    for depth in range(4):
        for tape in product(range(12), repeat=depth):
            w = ROOT
            for z in tape:
                w = evidence(w, z // 2, 2 * (z % 2) - 1)
            if w not in seen:
                plan = policy(w)
                ref = sum(
                    p * r.grade(law, plan)[-1]
                    for p, law in zip(w, r.w.LAWS, strict=True)
                )
                if terminal(w) != ref * SCALE:
                    raise ArithmeticError("envelope mismatch")
                seen.add(w)
            paths += 1
    return {
        "paths": paths,
        "unique": len(seen),
        "value": str(Q(terminal(ROOT), SCALE * sum(ROOT))),
        "envelopes": [[len(fs), n] for fs, n in envelope().items()],
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
