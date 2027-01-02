"""ZIRCON. Preserve a prior when projecting a learned probability contrast."""

import json
from fractions import Fraction as Q
from itertools import product


def project(p, r, d):
    """Return feasible posteriors at the smallest possible change in contrast.

    Even the unobserved branch stays bounded when r is zero or one.
    """
    p, r, d = map(Q, (p, r, d))
    if not 0 <= p <= 1 or not 0 <= r <= 1:
        raise ValueError("p and r must be probabilities")
    if r:
        d = min(p / r, max((p - 1) / r, d))
    if r < 1:
        d = min((1 - p) / (1 - r), max(-p / (1 - r), d))
    return p - r * d, p + (1 - r) * d


def check(p, r, d):
    a, b = project(p, r, d)
    gap = b - a
    if not (0 <= a <= 1 and 0 <= b <= 1 and gap * d >= 0 and abs(gap) <= abs(d)):
        raise ArithmeticError("infeasible or enlarged contrast")
    # A clipped contrast must touch a face blocking further movement.
    if d > gap and not ((r > 0 and a == 0) or (r < 1 and b == 1)):
        raise ArithmeticError("unnecessary upper clipping")
    if d < gap and not ((r > 0 and a == 1) or (r < 1 and b == 0)):
        raise ArithmeticError("unnecessary lower clipping")
    if project(p, r, gap) != (a, b) or project(p, 1 - r, -d) != (b, a):
        raise ArithmeticError("idempotence or outcome symmetry")
    joint = ((1 - r) * a, (1 - r) * (1 - a), r * b, r * (1 - b))
    if min(joint) < 0 or sum(joint) != 1:
        raise ArithmeticError("invalid joint law")
    return abs(gap - d), abs(joint[0] + joint[2] - p)


def study():
    probabilities = [Q(i, 16) for i in range(17)]
    contrasts = [Q(i, 16) for i in range(-16, 17)]
    total = edges = clipped = 0
    recovery = change = Q(0)
    for p, r, d in product(probabilities, probabilities, contrasts):
        loss, error = check(p, r, d)
        total += 1
        edges += int(r in (0, 1))
        clipped += int(loss > 0)
        recovery = max(recovery, error)
        change = max(change, loss)
    if recovery:
        raise ArithmeticError("prior not restored")
    return {
        "total": total,
        "edges": edges,
        "clipped": clipped,
        "unchanged": total - clipped,
        "max_restore_error": float(recovery),
        "max_contrast_change": float(change),
        "grid_denominator": 16,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
