"""LIMPET. When does a paid intervention beat rechecking the held event?"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod

SIGNS = (-1, 1)
SOURCES = ("A", "B")
FEE = Q(1, 24)
ABSTAIN = Q(3, 4)
ACTIONS = {
    "none": (False, ()),
    "fresh_A": (False, ("A",)),
    "fresh_B": (False, ("B",)),
    "force_A": (True, ("A",)),
    "force_B": (True, ("B",)),
    "force_AB": (True, SOURCES),
}


def utility(p):
    return max(p, 1 - p, ABSTAIN)


def likelihood(h, y, src, z):
    correct = Q(1) if src == h else Q(1, 3)
    return correct if y == z else 1 - correct


def analytical(paid, report, action):
    """Future signs are fair under either wiring, even given all past choices."""
    forced, sources = ACTIONS[action]
    # The corrected calibration names the opposite source. Its old delivery
    # determined the original action, not an additional sample of H.
    prior = {
        (h, y): Q(1 if h == paid else 5, 6) * likelihood(h, y, paid, report)
        for h, y in product(SOURCES, SIGNS)
    }
    if sum(prior.values()) != 1:
        raise ArithmeticError("conditional mass")
    current = -FEE * len(sources)
    adaptive = Q()
    fixed = dict.fromkeys(SOURCES, Q())
    identified = Q()
    details = []
    for replies in product(SIGNS, repeat=len(sources)):
        post = {
            (h, y): w
            * prod(
                (
                    likelihood(h, 1 if forced else y, j, z)
                    for j, z in zip(sources, replies, strict=True)
                ),
                start=Q(1),
            )
            for (h, y), w in prior.items()
        }
        mass = sum(post.values())
        if not mass:
            continue
        p = sum(w for (_, y), w in post.items() if y == 1) / mass
        current += mass * utility(p)
        exact = {
            j: sum(w for (h, _), w in post.items() if h == j) / mass for j in SOURCES
        }
        if max(exact.values()) == 1:
            identified += mass
        # A fixed schedule can still change its guess and abstain by history.
        later = {j: utility(v + (1 - v) / 3) - FEE for j, v in exact.items()}
        adaptive += mass * max(later.values())
        for j in SOURCES:
            fixed[j] += mass * later[j]
        details.append(
            {
                "replies": replies,
                "mass": str(mass),
                "positive": str(p),
                "h_A": str(exact["A"]),
                "next": [j for j in SOURCES if later[j] == max(later.values())],
            }
        )
    return current, adaptive, fixed, identified, details


def initial_paths(paid, report, action):
    """Independent latent enumeration from uniform H and held event Y."""
    forced, sources = ACTIONS[action]
    groups = {}
    for h, y, e in product(SOURCES, SIGNS, SOURCES):
        delivered = "B" if e == "A" else "A"
        if delivered != paid:
            continue
        # Work in joint masses until normalizing the original transcript.
        w = Q(1, 4) * Q(5 if e == h else 1, 6)
        if paid == h:
            if report != y:
                continue
        else:
            w *= Q(1 if report == y else 2, 3)
        for replies in product(SIGNS, repeat=len(sources)):
            v = w
            for src, z in zip(sources, replies, strict=True):
                true = 1 if forced else y
                if src == h:
                    v *= int(true == z)
                else:
                    v *= Q(1 if z == true else 2, 3)
            if v:
                groups.setdefault(replies, []).append((h, y, v))
    return groups


@cache
def suffix(weights, n, schedule):
    """Branch on both new outcomes and reports. Never condition on a hit.

    A fixed schedule is a tuple of sources, while None allows each history
    to choose anew. Identical unnormalized masses share a continuation.
    """
    if n == 0:
        return Q()
    if schedule is not None and len(schedule) != n:
        raise ValueError("invalid suffix")
    choices = SOURCES if schedule is None else schedule[:1]
    values = []
    for src in choices:
        net = -FEE * sum(weights)
        for z in SIGNS:
            by_sign = {-1: Q(), 1: Q()}
            by_h = dict.fromkeys(SOURCES, Q())
            for h, w in zip(SOURCES, weights, strict=True):
                for y in SIGNS:
                    joint = w / 2
                    if h == src:
                        joint *= int(y == z)
                    else:
                        joint *= Q(1 if y == z else 2, 3)
                    by_sign[y] += joint
                    by_h[h] += joint
            net += max(*by_sign.values(), ABSTAIN * sum(by_sign.values()))
            net += suffix(
                tuple(by_h[h] for h in SOURCES),
                n - 1,
                None if schedule is None else schedule[1:],
            )
        values.append(net)
    return max(values)


def paths(groups, action, n, schedule):
    z = score = Q()
    for rows in groups.values():
        pos = sum(w for _, y, w in rows if y == 1)
        neg = sum(w for _, y, w in rows if y == -1)
        z += pos + neg
        score += max(pos, neg, ABSTAIN * (pos + neg))
        w = tuple(sum((v for h, _, v in rows if h == s), Q()) for s in SOURCES)
        score += suffix(w, n, schedule)
    if z != Q(1, 4):
        raise ArithmeticError("original transcript mass")
    return score / z - len(ACTIONS[action][1]) * FEE


def case(paid, report):
    actions = {}
    summary = {n: {"adaptive": {}, "fixed": {}} for n in range(4)}
    comparisons = 0
    for action in ACTIONS:
        now, later, fixed, certain, branches = analytical(paid, report, action)
        groups = initial_paths(paid, report, action)
        for n, arm in summary.items():
            expected = now + n * later
            if paths(groups, action, n, None) != expected:
                raise ArithmeticError("adaptive mismatch")
            comparisons += 1
            arm["adaptive"][action] = expected
            precommitted = []
            for schedule in product(SOURCES, repeat=n):
                value = paths(groups, action, n, schedule)
                if value != now + sum(fixed[j] for j in schedule):
                    raise ArithmeticError("fixed mismatch")
                precommitted.append(value)
                comparisons += 1
            arm["fixed"][action] = max(precommitted)
        actions[action] = {
            "now": str(now),
            "later": str(later),
            "fixed_later": {k: str(v) for k, v in fixed.items()},
            "identified": str(certain),
            "branches": branches,
        }
    results = {}
    for n, arms in summary.items():
        record = {}
        for key, vals in arms.items():
            best = max(vals.values())
            record[key] = {
                "best": str(best),
                "actions": [j for j, v in vals.items() if v == best],
                "net": {k: str(v) for k, v in vals.items()},
            }
        record["adaptive_gain"] = str(
            max(arms["adaptive"].values()) - max(arms["fixed"].values())
        )
        results[n] = record
    return {"actions": actions, "horizons": results, "comparisons": comparisons}


def study():
    records = {f"{s}/{z}": case(s, z) for s, z in product(SOURCES, SIGNS)}
    return {
        "fee": str(FEE),
        "abstain": str(ABSTAIN),
        "records": records,
        "comparisons": sum(r["comparisons"] for r in records.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
