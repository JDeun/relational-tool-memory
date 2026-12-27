"""SMELT. Equal timing and equal first two predictive means need not imply equal actions."""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

S = (-1, 1)
R = Q(4, 5)
COST = Q(39, 100)
SLOW = Q(175, 256)
ACTIONS = ("skip", "check")


class Memory(NamedTuple):
    m: Q  # E[G]
    n: Q  # E[aG]
    c: Q  # E[a]


INITIAL = Memory(Q(), Q(), SLOW / 2)


def label(signs):
    return "".join("+" if z > 0 else "-" for z in signs)


def observe(prior, z):
    if z not in S:
        raise ValueError("a paid report must have a sign")
    m, n, c = prior
    den = 1 + R * z * m
    next_m = (n + R * z * c) / den
    # E[a^2 G | z] = E[a G | z]/2 since a is either 0 or 1/2.
    return den / 2, Memory(next_m, next_m / 2, (c + R * z * n) / den)


def trace(signs, initial=INITIAL):
    state = initial
    mass = Q(1)
    for z in signs:
        likelihood, state = observe(state, z)
        mass *= likelihood
    return mass, state


def compact(state):
    """Evaluate both first decisions with an optimal last action in each branch."""
    m, n, c = state
    threshold = R - 2 * COST
    skip = 1 + (abs(m) + max(abs(n), threshold)) / 2
    check = 1 + max(abs(m), R) / 2 - COST
    # Use unnormalized conditional means to avoid divisions in both branches.
    check += sum(max(abs(n + z * R * c), threshold * (1 + z * R * m)) for z in S) / 4
    return skip, check


def latent(signs):
    """Build the complete path distribution independently of the moment recurrence."""
    if len(signs) != 3:
        raise ValueError("three paid reports required")
    weights = {}
    for a, h, w in ((Q(1, 2), Q(1, 4), SLOW), (Q(), Q(1, 2), 1 - SLOW)):
        for path in product(S, repeat=5):
            v = w / 2
            for j in range(4):
                v *= h if path[j] != path[j + 1] else 1 - h
                if j < 3:
                    v *= Q(9, 10) if path[j] == signs[j] else Q(1, 10)
            key = (a, path[3], path[4])
            weights[key] = weights.get(key, Q()) + v
    mass = sum(weights.values())
    return mass, {k: v / mass for k, v in weights.items()}


def moments(joint):
    return Memory(
        sum(x * w for (_, x, _), w in joint.items()),
        sum(a * x * w for (a, x, _), w in joint.items()),
        sum(a * w for (a, _, _), w in joint.items()),
    )


def full_value(joint, check):
    # One common decision per observable history. A hit never becomes evidence.
    value = -COST * int(check)
    for z in S if check else (None,):
        now = {x: Q() for x in S}
        later = {y: Q() for y in S}
        for (_, x, y), mass in joint.items():
            if check:
                mass *= Q(9, 10) if x == z else Q(1, 10)
            now[x] += mass
            later[y] += mass
        skipped = max(later.values())
        checked = sum(
            max(v * (Q(9, 10) if u == y else Q(1, 10)) for y, v in later.items())
            for u in S
        ) - COST * sum(later.values())
        value += max(now.values()) + max(skipped, checked)
    return value


def decide(scores):
    return ACTIONS[int(scores[1] > scores[0])]


def verify(signs):
    mass, joint = latent(signs)
    p, state = trace(signs)
    full = tuple(full_value(joint, action) for action in (False, True))
    values = compact(state)
    if p != mass or state != moments(joint) or values != full:
        raise ArithmeticError("latent replay mismatch")
    return p, state, values


def repair(signs, index, reference):
    # Keep all three audit times and the actual later signs. A withdrawal
    # cancels the correction. The final two actions have not yet happened.
    probability, checkpoint = trace(signs[:index])
    edited = list(signs)
    versions = []
    for _ in range(3):
        edited[index] *= -1
        p, state = trace(edited[index:], checkpoint)
        values = compact(state)
        if (probability * p, state, values) != reference[tuple(edited)]:
            raise ArithmeticError(
                "repaired record disagrees with independent path expansion"
            )
        versions.append(
            {
                "record": label(edited),
                "choice": decide(values),
                "gap": str(values[1] - values[0]),
            }
        )
    if (
        versions[0] != versions[2]
        or tuple(edited) == signs
        or versions[1]["record"] != label(signs)
    ):
        raise ArithmeticError("edit did not reverse")
    return versions


def study():
    reference = {signs: verify(signs) for signs in product(S, repeat=3)}
    if sum(p for p, _, _ in reference.values()) != 1:
        raise ArithmeticError("missing record mass")
    rows = {}
    groups = {}
    optimum = Q()
    changed = 0
    for signs, (mass, state, values) in reference.items():
        optimum += mass * max(values)
        bucket = groups.setdefault((state.m, state.n), [Q(), Q(), Q()])
        bucket[0] += mass
        bucket[1] += mass * values[0]
        bucket[2] += mass * values[1]
        edits = [repair(signs, j, reference) for j in range(3)]
        changed += sum(t[0]["choice"] != t[1]["choice"] for t in edits)
        rows[label(signs)] = {
            "p": str(mass),
            "m": str(state.m),
            "n": str(state.n),
            "c": str(state.c),
            "slow": str(2 * state.c),
            "skip": str(values[0]),
            "check": str(values[1]),
            "gap": str(values[1] - values[0]),
            "choice": decide(values),
            "repairs": edits,
        }
    # Restrict only the first check to (m,n). The grouped rule is given the full
    # state thereafter, so its loss cannot be blamed on later estimation errors.
    grouped = sum(max(skip, check) for _, skip, check in groups.values())
    return {
        "records": rows,
        "best": str(optimum),
        "mn_only": str(grouped),
        "gap": str(optimum - grouped),
        "groups": [
            {
                "m": str(m),
                "n": str(n),
                "mass": str(p),
                "skip": str(u / p),
                "check": str(v / p),
                "choice": decide((u, v)),
            }
            for (m, n), (p, u, v) in sorted(groups.items())
        ],
        "exact_records": len(reference),
        "repairs": 9 * len(reference),
        "changed_first_actions": changed,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
