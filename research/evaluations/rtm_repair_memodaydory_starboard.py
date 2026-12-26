"""STARBOARD. Exact value of two independent observations at setting 11."""

import json
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple

BITS = (0, 1)
REPLIES = tuple(product(BITS, repeat=2))
UNKNOWN = (None, None)
COST = F(1, 16)
N = 12
CRITERIA = ("H", "J", "balanced")
POLICIES = ("none", "first", "second", "both", "fixed", "greedy", "adaptive")


class Value(NamedTuple):
    H: F
    J: F
    checks: F

    def gross(self, criterion):
        if criterion == "H":
            return self.H
        if criterion == "J":
            return self.J
        if criterion == "balanced":
            return (self.H + self.J) / 2
        raise ValueError(criterion)

    def net(self, criterion):
        return self.gross(criterion) - COST * self.checks

    def fields(self, criterion):
        return {
            **self._asdict(),
            "gross": self.gross(criterion),
            "net": self.net(criterion),
        }


class Policy(NamedTuple):
    # 0 stops, 1 and 2 identify the first mode probed.
    root: int
    follow: tuple[int, ...]
    value: Value

    def key(self, criterion):
        return self.value.net(criterion), -self.value.checks, -self.root


def distribution(counts, role, known):
    """Only the last cell of each relation remains unobserved initially."""
    if (
        len(counts) != 4
        or sum(counts) != N
        or min(counts) < 0
        or role not in ("A", "B")
    ):
        raise ValueError("Invalid latent population")
    if len(known) != 2 or any(x not in (None, 0, 1) for x in known):
        raise ValueError("Invalid intervention response")
    compatible = [
        r
        for r in REPLIES
        if all(a is None or a == b for a, b in zip(known, r, strict=True))
    ]
    a, b, c, d = counts
    # At 01 the pair is (1,0) for A and (1,1) for B. At 10 the reverse holds.
    mass = [a, 0, b, c] if role == "A" else [a, 0, c, b]
    joint = tuple(
        F(z, N) + (F(d, N * len(compatible)) if r in compatible else 0)
        for r, z in zip(REPLIES, mass, strict=True)
    )
    if sum(joint) != 1:
        raise ArithmeticError("Unnormalized posterior")
    return joint


def decision(joint, criterion):
    # The choice depends on the predictive distribution and no realized answers.
    def score(i):
        h = sum((2 - (i ^ j).bit_count()) * p for j, p in enumerate(joint)) / 2
        return Value(h, joint[i], F(0))

    choices = [score(i) for i in range(4)]
    i = max(
        range(4),
        key=lambda k: (choices[k].gross(criterion), choices[k].H, choices[k].J, -k),
    )
    return i, choices[i]


def revealed(state, mode, bit):
    if mode not in BITS or state[mode] is not None or bit not in BITS:
        raise ValueError("Invalid next observation")
    return (state[0], bit) if mode else (bit, state[1])


def probe(left, right):
    """Average before the reply, counting one additional observation."""
    return Value(
        (left.H + right.H) / 2,
        (left.J + right.J) / 2,
        1 + (left.checks + right.checks) / 2,
    )


def compare(counts, role, criterion):
    leaves = {
        s: decision(distribution(counts, role, s), criterion)
        for s in product((None, 0, 1), repeat=2)
    }
    stop = Policy(0, (), leaves[UNKNOWN][1])
    plans = {}
    contingent = []
    for m in BITS:
        outcomes = []
        for reply in BITS:
            s = revealed(UNKNOWN, m, reply)
            now = leaves[s][1]
            later = probe(*(leaves[revealed(s, 1 - m, z)][1] for z in BITS))
            outcomes.append((now, later))

        def make(first, take, branches):
            return Policy(
                first + 1, take, probe(*(branches[b][int(b in take)] for b in BITS))
            )

        # Enumerate all four subsets of replies on which to ask the other mode.
        for ask in ((), (0,), (1,), BITS):
            plans[m, ask] = make(m, ask, outcomes)
        follow = tuple(
            b
            for b, (x, y) in enumerate(outcomes)
            if y.net(criterion) > x.net(criterion)
        )
        contingent.append(plans[m, follow])

    def best(options):
        return max(options, key=lambda x: x.key(criterion))

    first = plans[0, ()]
    second = plans[1, ()]
    both = plans[0, BITS]
    if both.value != plans[1, BITS].value:
        raise ArithmeticError("Fixed two-probe result depends on order")
    fixed = best((stop, first, second, both))
    # Compare the three immediate plans only. At the second step the horizon is one.
    immediate = best((stop, first, second))
    greedy = contingent[immediate.root - 1] if immediate.root else stop
    adaptive = best((stop, *contingent))
    if adaptive != best((stop, *plans.values())):
        raise ArithmeticError("Bellman solution disagrees with complete policy search")
    policies = dict(
        zip(POLICIES, (stop, first, second, both, fixed, greedy, adaptive), strict=True)
    )
    g = [policies[k].value.gross(criterion) for k in POLICIES[:4]]
    interaction = g[3] - g[2] - g[1] + g[0]
    if min(g[1:3]) < g[0] or max(g[1:3]) > g[3]:
        raise ArithmeticError("More information decreased gross optimal utility")
    if criterion == "H" and (
        interaction
        or adaptive.value.net("H") != fixed.value.net("H")
        or greedy.value.net("H") != fixed.value.net("H")
    ):
        raise ArithmeticError("Separable individual rewards should add")
    return policies, interaction, leaves


def census(criterion):
    totals = {
        k: dict.fromkeys(("H", "J", "checks", "gross", "net"), F(0)) for k in POLICIES
    }
    interaction_counts = dict.fromkeys(("negative", "zero", "positive"), 0)
    gains = {
        k: {"wins": 0, "maxNetGain": F(0), "example": None} for k in ("greedy", "fixed")
    }
    extrema = {}
    cases = 0
    for a in range(N + 1):
        for b in range(N + 1 - a):
            for c in range(N + 1 - a - b):
                counts = (a, b, c, N - a - b - c)
                for role in ("A", "B"):
                    policies, delta, leaves = compare(counts, role, criterion)
                    cases += 1
                    interaction_counts[
                        "negative" if delta < 0 else "positive" if delta > 0 else "zero"
                    ] += 1
                    for name, p in policies.items():
                        for field, value in p.value.fields(criterion).items():
                            totals[name][field] += value
                    for key, direction in (("min", -1), ("max", 1)):
                        if (
                            key not in extrema
                            or direction * delta > direction * extrema[key]["delta"]
                        ):
                            extrema[key] = example(
                                counts, role, criterion, policies, leaves, delta
                            )
                    for k, record in gains.items():
                        gap = policies["adaptive"].value.net(criterion) - policies[
                            k
                        ].value.net(criterion)
                        if gap < 0:
                            raise ArithmeticError("Optimal policy is dominated")
                        record["wins"] += int(gap > 0)
                        if gap > record["maxNetGain"]:
                            record["maxNetGain"] = gap
                            record["example"] = example(
                                counts, role, criterion, policies, leaves, delta
                            )
    if cases != 910 or sum(interaction_counts.values()) != cases:
        raise ArithmeticError("Incomplete population")
    means = {
        name: {k: v / cases for k, v in row.items()} for name, row in totals.items()
    }
    return {
        "cases": cases,
        "means": means,
        "interaction": {**interaction_counts, **extrema},
        "adaptiveGains": gains,
    }


def example(counts, role, criterion, policies, leaves, delta):
    return {
        "counts": counts,
        "role": role,
        "delta": delta,
        "plans": {
            k: {"root": p.root, "follow": p.follow, **p.value.fields(criterion)}
            for k, p in policies.items()
        },
        "actions": {
            "".join("?" if x is None else str(x) for x in s): f"{out:02b}"
            for s, (out, _) in leaves.items()
        },
    }


def report():
    return {
        "denominator": N,
        "probeCost": COST,
        "criteria": {k: census(k) for k in CRITERIA},
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, default=str, indent=2))
