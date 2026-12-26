"""DAVIS. Exact predictive moments and one-check decisions in a latent environment."""

import json
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import comb, factorial, lcm, prod

import rtm_repair_memodaydory_ephemeris as ep

NOISE = (Q(0), Q(1, 16), Q(1, 8), Q(1, 4), Q(3, 8))
EDGE = (Q(1, 3), Q(2, 3), Q(5, 6))
BINS = tuple(product((False, True), range(3)))
FIELDS = ("H", "J", "checks", "net")


def feature(same, errors):
    """Symmetrize both event orders. X1 X2, (R1+R2)/2 and R1 R2 suffice."""
    u = 1 if same else -1
    b = 1 - errors
    c = -1 if errors == 1 else 1
    return (1, u * b, u * c, b, c)


ROWS = tuple(feature(*key) for key in BINS)


def mix(weights, rows):
    return tuple(
        sum(w * x for w, x in zip(weights, column, strict=True))
        for column in zip(*rows, strict=True)
    )


def histogram(law):
    """Check the likelihood of every ordered event pair inside each bin."""
    groups = {key: [] for key in BINS}
    for (z, e, f, y), mass in law.items():
        groups[((z ^ e) == f, e + (f ^ y))].append(mass)
    if (
        any(len(set(a)) != 1 for a in groups.values())
        or sum(map(len, groups.values())) != 16
    ):
        raise ArithmeticError("ordered records are not exchangeable within bins")
    return tuple(sum(a) for a in groups.values())


def scores(kind, name, moments):
    """Return H, J, checks, net multiplied by 128 and the moment mass.

    Branch values w, x, y, r are twice the unnormalized probability and
    first moments of the target X, Y and XY conditional on the probe.
    Reflection of both true and reported signs leaves R unchanged.
    """
    n, a, g, b, c = moments
    action, answers = name.split()
    h = j = 0
    for d, reply in zip((1, -1), answers.split("/")):
        if action == "stop":
            w, x, y, r = 2 * n, 0, 0, 2 * b
        elif action == "Z":
            w, x, y, r = n, d * a, d * g, b
        else:
            w, x, y, r = n + d * b, 0, 0, b + d * c
        u = 1 - 2 * int(reply[0])
        if kind == "joint":
            v = 1 - 2 * int(reply[1])
            h += 16 * (2 * w + u * x + v * y)
            j += 16 * (w + u * x + v * y + u * v * r)
        else:
            h += 32 * (w + u * (x if kind == "F" else y))
            j = h
    checks = 0 if action == "stop" else n
    return (h, j, 128 * checks, (h + j) // 2 - checks)


def labels(kind):
    answers = ("00", "01", "10", "11") if kind == "joint" else ("0", "1")
    return [
        action + " " + "/".join(replies)
        for action in ("stop", "Z", "E")
        for replies in product(answers, repeat=1 if action == "stop" else 2)
    ]


def events(law, kind, name):
    """Sum the event-level EPHEMERIS reward, independently of moments."""
    action, answers = name.split()
    replies = answers.split("/")
    value = Q(0) if action == "stop" else -ep.COST
    for (z, e, f, y), mass in law.items():
        idx = 0 if action == "stop" else z if action == "Z" else e
        value += mass * ep.reward(kind, replies[idx], f, y)
    return value


def histories(n):
    for sample in combinations_with_replacement(range(len(ROWS)), n):
        counts = tuple(sample.count(i) for i in range(len(ROWS)))
        yield sample, counts, factorial(n) // prod(map(factorial, counts))


def compare(kind, n, bins, moments, events_net, scale):
    names = labels(kind)
    totals = {method: [0] * 4 for method in ("full", "empirical")}
    denom = len(bins) * scale ** (n + 1)
    mass = disagree = strict = seen = 0
    for sample, counts, mult in histories(n):
        weights = [prod(row[i] for i in sample) for row in bins]
        belief = mix(weights, moments)
        empirical = mix(counts, ROWS)
        exact = [scores(kind, name, belief) for name in names]
        if tuple(v[-1] for v in exact) != mix(weights, events_net):
            raise ArithmeticError("mixture disagrees with event scores")
        # First maximum: stop, Z, E, then lexicographic answer strings.
        full = max(range(len(names)), key=lambda i: exact[i][-1])
        raw = max(
            range(len(names)), key=lambda i: scores(kind, names[i], empirical)[-1]
        )
        for method, idx in (("full", full), ("empirical", raw)):
            for j, value in enumerate(exact[idx]):
                totals[method][j] += mult * value
        p = mult * belief[0]
        mass += p
        disagree += p * (full != raw)
        strict += p * (exact[full][-1] > exact[raw][-1])
        seen += 1
    if mass != denom or seen != comb(n + 5, 5):
        raise ArithmeticError("histogram weighting")
    rows = {
        method: dict(zip(FIELDS, (Q(x, 128 * denom) for x in row), strict=True))
        for method, row in totals.items()
    }
    return {
        "kind": kind,
        "policies": len(names),
        "histograms": seen,
        "full_minus_empirical": rows["full"]["net"] - rows["empirical"]["net"],
        "disagreement": Q(disagree, denom),
        "strict_improvement": Q(strict, denom),
        **rows,
    }


def study():
    laws = [ep.law(*env) for env in product(NOISE, EDGE, (-1, 0, 1))]
    probs = [histogram(law) for law in laws]
    scale = lcm(*(v.denominator for p in probs for v in p))
    bins = [tuple(int(x * scale) for x in p) for p in probs]
    moments = [mix(row, ROWS) for row in bins]
    n = 8
    rows = []
    for kind in ep.KINDS:
        direct = []
        for law, m in zip(laws, moments, strict=True):
            row = []
            for name in labels(kind):
                value = events(law, kind, name) * 128 * scale
                if value != scores(kind, name, m)[-1]:
                    raise ArithmeticError("event disagreement")
                row.append(int(value))
            direct.append(row)
        rows.append(compare(kind, n, bins, moments, direct, scale))
    total = sum(row["policies"] for row in rows)
    return {
        "study": "DAVIS",
        "n": n,
        "uniform_environments": len(laws),
        "policies": total,
        "event_checks": len(laws) * total,
        "mixture_checks": sum(r["policies"] * r["histograms"] for r in rows),
        "feature_order": ["mass", "A", "G", "B", "C"],
        "bin_features": ROWS,
        "prior_moments": [
            Q(sum(v), scale * len(laws)) for v in zip(*moments, strict=True)
        ],
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
