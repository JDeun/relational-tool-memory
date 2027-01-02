"""TENCH. Two fully retained, equally costly histories can need different checks."""

import json
from fractions import Fraction as Q
from itertools import product

R = Q(4, 5)
COST = Q(13, 32)
S = (-1, 1)
# Initial signed moments (decay, mass, signed mass) for the two possible rates.
START = ((Q(1, 2), Q(5, 8), Q(0)), (Q(0), Q(3, 8), Q(0)))
SCHEDULES = ((True, True, False), (False, True, True))
ACTIONS = ("skip", "check")


def records():
    for schedule in SCHEDULES:
        for pair in product(S, repeat=2):
            signs = iter(pair)
            yield tuple(next(signs) if paid else 0 for paid in schedule)


def name(record):
    return "".join({1: "+", -1: "-", 0: "."}[z] for z in record)


def step(state, z):
    if z not in (-1, 0, 1):
        raise ValueError("bad report")
    # The probability of a skipped report is 1; the hidden clock still advances.
    scale = Q(1, 2) if z else Q(1)
    lifted = [
        (a, scale * (w + R * z * v), scale * (v + R * z * w)) for a, w, v in state
    ]
    mass = sum(w for _, w, _ in lifted)
    signed = sum(v for _, _, v in lifted)
    return (
        mass,
        (mass + abs(signed)) / 2,
        tuple((a, w / mass, a * v / mass) for a, w, v in lifted),
    )


def filter_record(record):
    mass = Q(1, len(SCHEDULES))
    state = START
    for z in record:
        p, _, state = step(state, z)
        mass *= p
    return mass, state


def value(state, n, check):
    total = -COST * int(check)
    for z in S if check else (0,):
        p, correct, new = step(state, z)
        total += correct
        if n > 1:
            total += p * max(value(new, n - 1, flag) for flag in (False, True))
    return total


def paths(record):
    # Enumerate the full latent trajectory, including both decision times.
    # A common observation history has one MAP decision across all its paths.
    weights = {}
    for j, (flip, prior) in enumerate(((Q(1, 4), Q(5, 8)), (Q(1, 2), Q(3, 8)))):
        for x in product(S, repeat=5):
            w = prior / 4  # first sign and independent reporting schedule
            for i in range(4):
                if i < 3 and record[i]:
                    w *= Q(9, 10) if record[i] == x[i] else Q(1, 10)
                w *= 1 - flip if x[i] == x[i + 1] else flip
            key = (j, x[3], x[4])
            weights[key] = weights.get(key, Q()) + w
    return weights


def by_paths(weights, check):
    # Conditional on a paid history, the probability of a correct guess is
    # the larger of the two joint masses. A hit is never shown to the policy.
    total = -COST * sum(weights.values()) * int(check)
    for z in S if check else (0,):
        now = {g: Q() for g in S}
        later = {g: Q() for g in S}
        for (_, a, b), w in weights.items():
            if z:
                w *= Q(9, 10) if z == a else Q(1, 10)
            now[a] += w
            later[b] += w
        skip = max(later.values())
        pay = sum(
            max(m * (Q(9, 10) if y == b else Q(1, 10)) for b, m in later.items())
            for y in S
        ) - COST * sum(later.values())
        total += max(now.values()) + max(skip, pay)
    return total / sum(weights.values())


def compare(record):
    p, state = filter_record(record)
    exact = paths(record)
    if p != sum(exact.values()):
        raise ArithmeticError("record mass")
    for j, (_, w, v) in enumerate(state):
        for sign in S:
            mass = sum(
                m for (rate, g, _), m in exact.items() if rate == j and g == sign
            )
            if mass != (w + sign * v) * p / 2:
                raise ArithmeticError("hidden rate or sign")
    scores = tuple(value(state, 2, b) for b in (False, True))
    if scores != tuple(by_paths(exact, b) for b in (False, True)):
        raise ArithmeticError("action values differ")
    return p, state, scores


def repair(record, index):
    # Edit a received sign only. The paid schedule stays fixed. Withdrawing the
    # correction restores the original reading, not a newly requested reading.
    if not record[index]:
        raise ValueError("no paid response at this slot")
    paid = tuple(bool(z) for z in record)
    _, prefix = filter_record(record[:index])
    observed = list(record)
    rows = []
    for _ in range(3):
        observed[index] *= -1
        if tuple(bool(z) for z in observed) != paid:
            raise ArithmeticError("schedule changed")
        updated = prefix
        for z in observed[index:]:
            _, _, updated = step(updated, z)
        _, full, values = compare(tuple(observed))
        if updated != full:
            raise ArithmeticError("suffix repair")
        rows.append(
            {
                "record": name(observed),
                "joint": [[str(w), str(v)] for _, w, v in updated],
                "next": ACTIONS[int(values[1] > values[0])],
            }
        )
    if rows[0] != rows[2] or rows[1]["record"] != name(record):
        raise ArithmeticError("non-reversible edit")
    return rows


def study():
    out = {}
    groups = {}
    total = best = Q()
    for record in records():
        p, state, scores = compare(record)
        q = sum(v for _, _, v in state)
        decision = int(scores[1] > scores[0])
        groups.setdefault(q, [Q(), Q(), Q()])
        groups[q][0] += p
        groups[q][1] += p * scores[0]
        groups[q][2] += p * scores[1]
        best += p * scores[decision]
        total += p
        out[name(record)] = {
            "p": str(p),
            "mean": str(q),
            "slow": str(state[0][1]),
            "skip": str(scores[0]),
            "check": str(scores[1]),
            "gap": str(scores[1] - scores[0]),
            "choice": ACTIONS[decision],
            "repairs": {i: repair(record, i) for i, z in enumerate(record) if z},
        }
    if total != 1:
        raise ArithmeticError("incomplete record support")
    # Restrict only the first check. Give the scalar rule even a fresh exact
    # predictive mean for each later guess, so no loss is charged for filtering.
    restricted = sum(max(skip, check) for _, skip, check in groups.values())
    return {
        "records": out,
        "total": str(total),
        "groups": {
            str(q): {
                "mass": str(p),
                "skip": str(skip / p),
                "check": str(check / p),
                "choice": ACTIONS[int(check > skip)],
            }
            for q, (p, skip, check) in groups.items()
        },
        "best": str(best),
        "mean_only": str(restricted),
        "gap": str(best - restricted),
        "repairs": sum(len(row["repairs"]) * 3 for row in out.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
