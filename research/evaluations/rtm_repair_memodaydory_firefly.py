"""FIREFLY. Separate repairs of recorded evidence from an unsupported new check."""

import json
from fractions import Fraction as Q
from typing import NamedTuple

RATES = (Q(0), Q(1, 64), Q(1, 8), Q(1, 2))
COST = Q(1, 16)
I = (Q(1), Q(0), Q(0), Q(1))


class Entry(NamedTuple):
    action: str
    reply: int | None


# The public sequence of check opportunities is unchanged in every revision.
# A scheduled audit is always paid. An optional check is paid only if worthwhile.
ACCURACY = (Q(15, 16), Q(3, 4), Q(7, 8), Q(2, 3), Q(4, 5))
DELIVERED = (
    Entry("audit", 1),
    Entry("skip", None),
    Entry("audit", -1),
    Entry("audit", 1),
    Entry("audit", -1),
)


def bias(index, entry):
    if entry.reply is None:
        # Missing evidence is neutral even if the action is known.
        return Q(0)
    if entry.action == "skip" or entry.reply not in (-1, 1):
        raise ValueError("invalid paid observation")
    return (2 * ACCURACY[index] - 1) * entry.reply


def multiply(l, r):
    a, b, c, d = l
    e, f, g, h = r
    return (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)


def leaf(rate, b):
    k = 1 - 2 * rate
    return (Q(1), b, k * b, k)


def build(rate, log):
    # Pad with identities, never with elapsed but unobserved transitions.
    width = 1 << (len(log) - 1).bit_length()
    tree = [I] * (2 * width)
    for j, entry in enumerate(log):
        tree[width + j] = leaf(rate, bias(j, entry))
    for i in range(width - 1, 0, -1):
        tree[i] = multiply(tree[2 * i + 1], tree[2 * i])
    return tree


def replace(tree, rate, index, entry):
    width = len(tree) // 2
    i = width + index
    tree[i] = leaf(rate, bias(index, entry))
    steps = 0
    while i > 1:
        i //= 2
        tree[i] = multiply(tree[2 * i + 1], tree[2 * i])
        steps += 1
    return steps


def from_trees(trees):
    # Equal prior rate masses and initially balanced signs.
    roots = [tree[1] for tree in trees]
    z = sum(m[0] for m in roots)
    return tuple(((w + s) / (2 * z), (w - s) / (2 * z)) for w, _, s, _ in roots)


def replay(log):
    """Independent forward filter in the positive/negative population basis."""
    states = [(Q(1, 2 * len(RATES)),) * 2 for _ in RATES]
    for i, item in enumerate(log):
        updated = []
        for (pos, neg), rate in zip(states, RATES, strict=True):
            if item.reply is not None:
                a = ACCURACY[i]
                chance = a if item.reply == 1 else 1 - a
                pos *= chance
                neg *= 1 - chance
            updated.append(
                ((1 - rate) * pos + rate * neg, rate * pos + (1 - rate) * neg)
            )
        z = sum(x + y for x, y in updated)
        states = [(x / z, y / z) for x, y in updated]
    return tuple(states)


def probability(state):
    return sum(x for x, _ in state)


def optional(p):
    # Expected MAP accuracy given a binary symmetric report, less check cost.
    r = ACCURACY[1]
    paid = max(p * r, (1 - p) * (1 - r)) + max(p * (1 - r), (1 - p) * r) - COST
    return "check" if paid > max(p, 1 - p) else "skip"


def revised_policy(log):
    # Slot zero is already closed. Stop before consuming any unsupported reply.
    p = probability(replay(log[:1]))
    act = optional(p)
    out = {"prior": str(p), "action": act, "index": 1}
    if act == "check":
        if log[1].action != act or log[1].reply is None:
            return {**out, "status": "defer", "decision": None}
        r = ACCURACY[1] if log[1].reply == 1 else 1 - ACCURACY[1]
        p = p * r / (p * r + (1 - p) * (1 - r))
    return {**out, "status": "identified", "decision": 1 if p >= Q(1, 2) else -1}


def support():
    # Mathematical witnesses only. Lower bound the joint mass of the original
    # transcript, a constant hidden path, and a matching unobserved sign.
    # No missing reply enters the recorded-history or revised-policy filter.
    masses = {}
    for sign in (-1, 1):
        mass = Q(1, 2 * len(RATES))  # take the h=0 component only
        for i, item in enumerate(DELIVERED):
            if item.reply is not None:
                mass *= ACCURACY[i] if item.reply == sign else 1 - ACCURACY[i]
        mass *= ACCURACY[1]
        if mass <= 0:
            raise ArithmeticError("unsupported witness")
        masses[str(sign)] = str(mass)
    r = ACCURACY[1]
    return {
        "original_joint_lower_bounds": masses,
        "possible_posterior": [str(1 - r), str(r)],
        "check_net": str(r - COST),
        "skip_net": "1/2",
    }


def audit():
    log = list(DELIVERED)
    trees = [build(rate, log) for rate in RATES]
    versions = {}
    for label, reply in (
        ("delivered", 1),
        ("corrected", -1),
        ("withdrawn", None),
        ("reapplied", -1),
    ):
        log[0] = Entry("audit", reply)
        steps = 0
        if label != "delivered":
            steps = sum(
                replace(tree, h, 0, log[0])
                for h, tree in zip(RATES, trees, strict=True)
            )
        exact = replay(log)
        if exact != from_trees(trees):
            raise ArithmeticError("repaired rate or sign mass differs")
        versions[label] = {
            "joint": [[str(x), str(y)] for x, y in exact],
            "next_positive": str(probability(exact)),
            "products": steps,
            "policy": revised_policy(log),
        }
    if versions["corrected"] != versions["reapplied"]:
        raise ArithmeticError("non-reversible edit")
    if versions["withdrawn"]["policy"]["status"] != "defer":
        raise ArithmeticError("invented evidence")
    if versions["delivered"]["policy"]["action"] != DELIVERED[1].action:
        raise ArithmeticError("invalid logged choice")
    return {
        "rates": list(map(str, RATES)),
        "versions": versions,
        "witness": support(),
        "exact_matches": len(versions),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
