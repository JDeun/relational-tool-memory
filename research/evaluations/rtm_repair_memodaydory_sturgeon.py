"""STURGEON. Risk under two sign-reversed priors with a shared unknown relation."""

import json
from fractions import Fraction as Q
from typing import NamedTuple

import rtm_repair_memodaydory_lamprey as lamp

HALF = Q(1, 2)
COSTS = (Q(1, 64), Q(1, 16), Q(1, 8))
FORWARD = tuple(Q(n, 16) for n in (11, 1, 3, 1))
REVERSE = tuple(FORWARD[i ^ 1] for i in range(4))
MIX = tuple((a + b) / 2 for a, b in zip(FORWARD, REVERSE, strict=True))
UNIFORM = (Q(1, 4),) * 4


class Value(NamedTuple):
    hits: Q
    calls: Q

    def net(self, fee):
        return self.hits - fee * self.calls

    def summary(self, fee):
        return {
            "hits": str(self.hits),
            "calls": str(self.calls),
            "net": str(self.net(fee)),
        }


def average(a, b):
    return Value((a.hits + b.hits) / 2, (a.calls + b.calls) / 2)


def reflect(node):
    """Negate every observed and predicted sign, keeping experimental inputs fixed.

    Stored conditional values refer to the reflected prior at each node.
    """
    if not node.probe:
        return node._replace(answer=tuple(-a for a in node.answer))
    return node._replace(children=tuple(reflect(c) for c in reversed(node.children)))


def evaluate(node, world):
    """Score the frozen tree by all receipt paths, without reoptimizing in world."""
    hits = calls = Q()
    for hidden, weight in enumerate(world):
        total = Q()
        for mass, success, length in lamp.paths(node, hidden, HALF):
            total += mass
            hits += weight * success
            calls += weight * length
        if total != 1:
            raise ArithmeticError("incomplete path law")
    return Value(hits, calls)


def marginals(p):
    # True signs at (1,+1) and (1,-1). Joint states ++, --, +-, -+.
    return p[0] + p[2], p[0] + p[3]


def drop_correlation(p):
    a, b = marginals(p)
    return (a * b, (1 - a) * (1 - b), a * (1 - b), (1 - a) * b)


def transfer(p, probe):
    """Predict the untested condition immediately after one receipt."""
    other = int(probe == 1)
    rows = {}
    for receipt in lamp.RESPONSES:
        mass, new = lamp.update(p, probe, receipt)
        rows[lamp.LABEL[receipt]] = {
            "mass": str(mass),
            "other_positive": str(marginals(new)[other]),
            "other_choice": lamp.stop(new, HALF).answer[other],
        }
    return rows


def comparison(values, fee):
    a, b = values
    return {
        "forward": a.summary(fee),
        "reverse": b.summary(fee),
        "worst": str(min(a.net(fee), b.net(fee))),
        "average": str(average(a, b).net(fee)),
    }


def study(fee):
    # Policies, tie rule and randomization are fixed before either world is scored.
    trees = {}
    first = {}
    for name, prior in (("forward", FORWARD), ("uniform", UNIFORM), ("mixture", MIX)):
        choices = lamp.policy(prior, 3, HALF, fee, False)
        node, top = choices[0]
        trees[name] = node
        first[name] = [lamp.LABEL[t.probe] for t, v in choices if v == top]
        if evaluate(node, prior) != Value(node.hits, node.count):
            raise ArithmeticError("policy value differs from path sum")
    optimal = trees["mixture"]
    trees["reflected"] = reflect(optimal)
    trees["both_once"] = lamp.fixed(MIX, (1, -1), HALF)
    # Matched one-call schedules isolate transfer from differences in stopping.
    trees["one_joint"] = lamp.fixed(MIX, (1,), HALF)
    trees["one_independent"] = lamp.fixed(UNIFORM, (1,), HALF)
    scores = {
        name: (evaluate(node, FORWARD), evaluate(node, REVERSE))
        for name, node in trees.items()
    }
    if scores["reflected"] != scores["mixture"][::-1]:
        raise ArithmeticError("reflection failed to exchange the two risks")
    a, b = scores["mixture"]
    if average(a, b) != Value(optimal.hits, optimal.count):
        raise ArithmeticError("mixture failed linearity")
    # min(V+, V-) <= (V+ + V-)/2 <= Bayes optimum for MIX, even for
    # randomized policies. A single fair coin before the first probe suffices.
    scores["symmetrized"] = tuple(
        average(v, r)
        for v, r in zip(scores["mixture"], scores["reflected"], strict=True)
    )
    bound = optimal.net(fee)
    if any(v.net(fee) != bound for v in scores["symmetrized"]):
        raise ArithmeticError("symmetrization failed to attain the bound")
    if any(average(*pair).net(fee) > bound for pair in scores.values()):
        raise ArithmeticError("a policy exceeded the Bayes bound")
    return {
        "upper_bound": str(bound),
        "first": first,
        "trees": {k: t.tree() for k, t in trees.items()},
        "policies": {k: comparison(pair, fee) for k, pair in scores.items()},
        "mixture_attains": min(a.net(fee), b.net(fee)) == bound,
        "symmetrized_attains": True,
        "joint_minus_independent": {
            case: str(average(*scores[j]).net(fee) - average(*scores[i]).net(fee))
            for case, j, i in (
                ("adaptive", "mixture", "uniform"),
                ("one", "one_joint", "one_independent"),
            )
        },
    }


def audit():
    independent = drop_correlation(MIX)
    if independent != UNIFORM or marginals(independent) != marginals(MIX):
        raise ArithmeticError("unmatched prediction marginals")
    return {
        "relation_order": lamp.NAMES,
        "response_order": lamp.RESPONSES,
        "prior": {
            name: list(map(str, p))
            for name, p in (
                ("forward", FORWARD),
                ("reverse", REVERSE),
                ("mixture", MIX),
                ("uniform", UNIFORM),
            )
        },
        "transfer": {
            lamp.LABEL[w]: {
                "mixture": transfer(MIX, w),
                "uniform": transfer(independent, w),
            }
            for w in lamp.CHOICES
        },
        "cases": {str(fee): study(fee) for fee in COSTS},
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, separators=(",", ":")))
