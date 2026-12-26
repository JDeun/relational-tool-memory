"""IBEX. Identify candidate reliability using one reference or a repeated reference."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

SIGNS = (-1, 1)
OUTCOMES = tuple(product(SIGNS, repeat=2))
CANDIDATES = tuple(Q(i, 4) for i in (-3, -1, 1, 3))
REFERENCES = (Q(1, 4), Q(3, 4))
ACTIONS = ("fallback", "trust", "reverse")


def law(r, b, h=Q(0)):
    """X=EF, Y=EF'. A copy forces Y=X and leaves both marginals fixed."""
    r, b, h = map(Q, (r, b, h))
    if abs(r) > 1 or abs(b) > 1 or not 0 <= h <= 1:
        raise ValueError("invalid mean or copy probability")
    mu = r * b
    cross = b * b + h * (1 - b * b)
    return tuple((1 + (x + y) * mu + x * y * cross) / 4 for x, y in OUTCOMES)


def enumerate_errors(r, b, h):
    """Integrate the independent errors, sharing E within the same event."""
    p = dict.fromkeys(OUTCOMES, Q(0))
    for e, f, g in product(SIGNS, repeat=3):
        mass = (1 + r * e) * (1 + b * f) * (1 + b * g) * Q(1, 8)
        p[e * f, e * g] += (1 - h) * mass
        p[e * f, e * f] += h * mass
    return tuple(p[key] for key in OUTCOMES)


def moments(p):
    if len(p) != 4 or sum(p) != 1 or min(p) < 0:
        raise ValueError("invalid pair law")
    x, y, xy = (
        sum(
            q * v[i]
            for q, v in zip(p, ((a, b, a * b) for a, b in OUTCOMES), strict=True)
        )
        for i in range(3)
    )
    if x != y:
        raise ValueError("unequal report marginals")
    return x, xy


def candidates(mu, cross, refs=REFERENCES):
    """All compatible triples on the declared finite grid for arbitrary copy rate."""
    out = []
    for r, b in product(CANDIDATES, refs):
        if r * b != mu:
            continue
        h = (cross - b * b) / (1 - b * b)
        if 0 <= h <= 1:
            out.append((r, b, h))
    return out


def terminal(r):
    """On a fresh target, select the Bayes action with fallback winning ties."""
    scores = (Q(3, 4), (1 + r) / 2, (1 - r) / 2)
    best = max(scores)
    return ACTIONS[scores.index(best)], best


def partition(envs, single):
    """Uniform prior over environments. Conditioning uses only the observable law."""
    groups = defaultdict(list)
    for r, b in envs:
        p = law(r, b)
        key = (p[0] + p[1], p[2] + p[3]) if single else p
        groups[key].append((r, b))
    rows = []
    value = Q(0)
    for key, members in sorted(groups.items()):
        mean = sum(r for r, _ in members) / len(members)
        action, hit = terminal(mean)
        mass = Q(len(members), len(envs))
        value += mass * hit
        rows.append(
            {
                "law": key,
                "members": members,
                "mass": mass,
                "mean_r": mean,
                "action": action,
                "hit": hit,
            }
        )
    return {"classes": len(rows), "accuracy": value, "rows": rows}


def witness(sign):
    """Two different optimal actions with the very same observation distribution."""
    weak = Q(sign, 4)
    strong = 3 * weak
    low, high = REFERENCES
    p = law(weak, high)
    mu, cross = moments(p)
    matches = candidates(mu, cross)
    if len(matches) != 2 or any(law(*case) != p for case in matches):
        raise ArithmeticError("incomplete equivalence witness")
    first = next(case for case in matches if case[0] == strong)
    if first[1] != low or terminal(strong)[0] == terminal(weak)[0]:
        raise ArithmeticError("no decision conflict")
    return {
        "law": p,
        "mu": mu,
        "cross": cross,
        "matches": matches,
        "actions": [terminal(case[0])[0] for case in matches],
        "min_copy_for_strong": first[2],
        "cross_overlap": [cross, Q(1)],
    }


def evaluate():
    envs = tuple(product(CANDIDATES, REFERENCES))
    signed = tuple(product(CANDIDATES, CANDIDATES))
    checks = 0
    for r, b in signed:
        for h in (Q(0), Q(1, 2), Q(1)):
            p = law(r, b, h)
            if p != enumerate_errors(r, b, h) or p != law(-r, -b, h):
                raise ArithmeticError("inconsistent sign symmetry or mixture")
            mu, cross = moments(p)
            if mu != r * b or cross != h + (1 - h) * b * b:
                raise ArithmeticError("wrong moments")
            if h != 1 and b > 0:
                roots = [v for v in REFERENCES if v * v == (cross - h) / (1 - h)]
                if roots != [b] or mu / roots[0] != r:
                    raise ArithmeticError("failed positive-reference inversion")
            checks += 1
    return {
        "single_order": SIGNS,
        "pair_order": OUTCOMES,
        "checks": checks,
        "single": partition(envs, True),
        "pair": partition(envs, False),
        "unknown_polarity": partition(signed, False),
        "unknown_copy": [witness(s) for s in SIGNS],
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, default=str, separators=(",", ":")))
