"""GARGANEY. Robust gain of a fixed source check over a fixed no-check answer.

q is the probability of R=1 after the passive report. Given R=r, the
inspection S disagrees with r with probability e[r] and the final bit Y
is positive with probability p[r]. S and Y are independent conditional
on R. Without this assumption the four rates alone need not specify the
joint distribution. The policy knows only q and the center estimates.

Write b for the fixed no-check bit and a[s] for the fixed checked bit.
The expected difference in utility is

  sum_r Pr(R=r) * (2*p[r]-1) * ((1-e[r])*a[r] + e[r]*a[1-r] - b) - cost.

This expression is affine in any single parameter with all others fixed.
Moving one coordinate at a time to a minimizing endpoint cannot raise the
gain. Hence a minimum over the box occurs at a vertex, including clipped
boxes. The two conditional rates need not change in the same direction.
No response or baseline is refitted at those vertices.
"""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

BITS = (0, 1)
COST = Q(1, 64)
CHANNEL_ERROR = Q(1, 16)
ANSWER_ERROR = Q(1, 4)
POLICIES = ("point", "channel", "joint")


class Rule(NamedTuple):
    skip: int
    replies: tuple[int, int]


def atoms(q, errors, answers):
    """Enumerate (R,S,Y) under the specified conditional independence."""
    for r, s, y in product(BITS, repeat=3):
        mass = q if r else 1 - q
        mass *= errors[r] if s != r else 1 - errors[r]
        mass *= answers[r] if y else 1 - answers[r]
        yield r, s, y, mass


def fit(q, errors, answers):
    """Ties predict zero, including a reply of probability zero."""
    joint = [[Q(), Q()], [Q(), Q()]]
    for _, s, y, mass in atoms(q, errors, answers):
        joint[s][y] += mass
    skip = int(sum(pair[1] - pair[0] for pair in joint) > 0)
    replies = tuple(int(one > zero) for zero, one in joint)
    return Rule(skip, replies)


def gain(q, errors, answers, rule):
    """Cross-check the signed difference against the two full hit sums."""
    value = -COST
    for r, weight in enumerate((1 - q, q)):
        checked = (1 - errors[r]) * rule.replies[r] + errors[r] * rule.replies[1 - r]
        value += weight * (2 * answers[r] - 1) * (checked - rule.skip)
    normal = paid = stop = Q()
    for _, s, y, mass in atoms(q, errors, answers):
        normal += mass
        stop += mass * (rule.skip == y)
        paid += mass * (rule.replies[s] == y)
    if normal != 1 or value != paid - stop - COST:
        raise ArithmeticError("Joint expansion disagrees with fixed-rule gain")
    return value


def interval(center, radius):
    if not 0 <= center <= 1 or radius < 0:
        raise ValueError("Invalid probability interval")
    return max(Q(0), center - radius), min(Q(1), center + radius)


def worst(q, errors, answers, rule, joint):
    """Exact box minimum and a witness in e0,e1,p0,p1 order."""
    box = [interval(e, CHANNEL_ERROR) for e in errors]
    box.extend(interval(p, ANSWER_ERROR) if joint else (p,) for p in answers)
    value, vertex = min((gain(q, v[:2], v[2:], rule), v) for v in product(*box))
    # A separate minimization over the two independent source terms
    # also checks that the joint vertex product covers both directions.
    separate = -COST
    for r, weight in enumerate((1 - q, q)):
        separate += weight * min(
            (2 * p - 1)
            * (
                (rule.replies[r] - rule.skip)
                + e * (rule.replies[1 - r] - rule.replies[r])
            )
            for e, p in product(box[r], box[2 + r])
        )
    if separate != value:
        raise ArithmeticError("Source-wise minimum disagrees with vertices")
    return value, vertex


def case(q, e, a, b):
    q, e, a, b = map(Q, (q, e, a, b))
    if not all(0 <= x <= 1 for x in (q, e, a, b)):
        raise ValueError("Expected probabilities")
    errors = (e, e)
    answers = (a, b)
    rule = fit(q, errors, answers)
    point = gain(q, errors, answers, rule)
    channel, channel_vertex = worst(q, errors, answers, rule, False)
    joint, joint_vertex = worst(q, errors, answers, rule, True)
    if not joint <= channel <= point:
        raise ArithmeticError("Nested uncertainty sets out of order")
    gains = {"point": point, "channel": channel, "joint": joint}
    return {
        "q": q,
        "e": e,
        "p": answers,
        "rule": rule._asdict(),
        "gain": gains,
        "call": {k: gains[k] > 0 for k in POLICIES},
        "channelVertex": channel_vertex,
        "jointVertex": joint_vertex,
    }


def stats(rows):
    out = {}
    for policy in POLICIES:
        paid = [row for row in rows if row["call"][policy]]
        out[policy] = {
            "calls": len(paid),
            "possibleLoss": sum(row["gain"]["joint"] < 0 for row in paid),
            "possibleLossChannelOnly": sum(row["gain"]["channel"] < 0 for row in paid),
            "worstTie": sum(row["gain"]["joint"] == 0 for row in paid),
            "guaranteedPositive": sum(row["gain"]["joint"] > 0 for row in paid),
            "minJointGainWhenCalled": min(
                (row["gain"]["joint"] for row in paid), default=None
            ),
        }
    return out


def counterexamples(rows):
    """Return the most negative witness in each category, when present."""
    out = {}
    for key, policy, scope in (
        ("pointFailsChannel", "point", "channel"),
        ("pointFailsJoint", "point", "joint"),
        ("channelFailsJoint", "channel", "joint"),
    ):
        candidates = [
            row for row in rows if row["call"][policy] and row["gain"][scope] < 0
        ]
        out[key] = min(candidates, key=lambda row: row["gain"][scope], default=None)
    return out


def study():
    rates = (1, 6, 10, 15)
    rows = [
        case(Q(q, 16), Q(e, 16), Q(a, 4), Q(b, 4))
        for q, e, a, b in product((4, 6, 10, 12), rates, range(5), range(5))
    ]
    return {
        "summary": {
            "conditions": len(rows),
            "policies": stats(rows),
            "byError": {
                str(Q(e, 16)): stats([r for r in rows if r["e"] == Q(e, 16)])
                for e in rates
            },
            "counterexamples": counterexamples(rows),
        },
        "note": "Gains compare two fixed center rules net of the inspection fee. Call only on strictly positive gain. PossibleLoss uses the full joint box. Vertex order is e0,e1,p0,p1. Conditional independence of S and Y given R is assumed.",
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
