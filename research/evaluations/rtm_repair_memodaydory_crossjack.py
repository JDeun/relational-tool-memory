"""CROSSJACK. When does a second diagnostic require a third prior moment?"""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from typing import NamedTuple

SUPPORT = (1, 3, 5, 7)  # p = x/8
COSTS = (128, 64, 32, 16)
PATHS = ("", "0", "1", "00", "01", "10", "11")
UNIT = 8 * 32**2


def priors():
    for a in range(17):
        for b in range(17 - a):
            for c in range(17 - a - b):
                yield (a, b, c, 16 - a - b - c)


def moments(w):
    return tuple(
        sum(n * x**k for n, x in zip(w, SUPPORT, strict=True)) for k in range(4)
    )


def masses(w):
    """Unnormalized joint counts for a diagnostic path and separate target F."""
    law = {}
    for path in PATHS:
        y = [0, 0]
        for x, weight in zip(SUPPORT, w, strict=True):
            z = 4 + 3 * x  # 32 * P(Z=1 | p)
            count = (
                weight
                * 32 ** (2 - len(path))
                * z ** path.count("1")
                * (32 - z) ** path.count("0")
            )
            y[0] += count * (8 - x)
            y[1] += count * x
        law[path] = tuple(y)
    for path in PATHS[:3]:
        if any(law[path][a] != law[path + "0"][a] + law[path + "1"][a] for a in (0, 1)):
            raise ArithmeticError("Diagnostic mass")
    return law


def from_moments(m, path):
    """Evaluate the likelihood polynomials in x = 8p by coefficients."""
    poly = [32 ** (2 - len(path))]
    for z in path:
        u, v = (4, 3) if z == "1" else (28, -3)
        poly = [u * a + v * b for a, b in zip(poly + [0], [0] + poly, strict=True)]
    total = 8 * sum(a * m[i] for i, a in enumerate(poly))
    one = sum(a * m[i + 1] for i, a in enumerate(poly))
    return total - one, one


class Node(NamedTuple):
    hits: int
    checks: int
    net: int
    choices: tuple
    answer: int


def policy(law, depth, den):
    """Values include path mass. Equal action values and answer ties prefer zero."""
    nodes = {}
    for path in reversed(PATHS[: 2 ** (depth + 1) - 1]):
        a, b = law[path]
        value = max(a, b) * den
        stop = Node(max(a, b), 0, value, (0,), int(b > a))
        nodes[path] = stop
        if len(path) < depth:
            x, y = nodes[path + "0"], nodes[path + "1"]
            checks = a + b + x.checks + y.checks
            hits = x.hits + y.hits
            net = den * hits - checks
            if net > value:
                nodes[path] = Node(hits, checks, net, (1,), stop.answer)
            elif net == value:
                nodes[path] = stop._replace(choices=(0, 1))
    # Cross-check the root against all individual nonrandom trees.
    # A tree returns a list of terminal paths and one answer per path.
    if nodes[""].net != brute(law, depth, den):
        raise ArithmeticError("Decision tree envelope")
    return nodes


def leaves(prefix, depth):
    for answer in (0, 1):
        yield ((prefix, answer),)
    if depth:
        for left, right in product(
            leaves(prefix + "0", depth - 1), leaves(prefix + "1", depth - 1)
        ):
            yield left + right


TREES = {d: tuple(leaves("", d)) for d in (0, 1, 2)}


def brute(law, depth, den):
    payoff = {
        (p, a): den * row[a] - len(p) * sum(row)
        for p, row in law.items()
        for a in (0, 1)
    }
    return max(sum(payoff[leaf] for leaf in tree) for tree in TREES[depth])


def loss(law, full, shared, den, path=""):
    """Bellman regret along the shared policy: first decision, next, response."""
    own, common = full[path], shared[path]
    gaps = [0, 0, 0]
    if common.choices[0] == 0:
        if len(path) < 2:
            gaps[len(path)] = own.net - max(law[path]) * den
        gaps[2] = den * (max(law[path]) - law[path][common.answer])
    else:
        children = [path + "0", path + "1"]
        gaps[len(path)] = own.net + sum(law[path]) - sum(full[p].net for p in children)
        for p in children:
            child = loss(law, full, shared, den, p)
            gaps = [a + b for a, b in zip(gaps, child, strict=True)]
    if min(gaps) < 0:
        raise ArithmeticError("Negative loss")
    return gaps


def summarize(w, path, law):
    mass = sum(law[path])
    return {"prior": w, "targetOne": Fraction(law[path][1], mass)}


def conflict(group, path, plans=None, reachable=False):
    """Require disjoint optima, not just different tie-broken choices."""
    opposing = {}
    for w, law in group:
        if plans is None:
            x, y = law[path]
            if x == y:
                continue
            choice = int(y > x)
        else:
            if reachable and plans[w][""].choices != (1,):
                continue
            options = plans[w][path].choices
            if len(options) != 1:
                continue
            choice = options[0]
        opposing[choice] = summarize(w, path, law)
        if len(opposing) == 2:
            return {"path": path, "zero": opposing[0], "one": opposing[1]}
    return None


def compare(groups, depth, den):
    full_score = [0, 0, 0]
    common_score = [0, 0, 0]
    gaps = [0, 0, 0]
    total = loss_groups = loss_priors = tied = 0
    conflicts = {"first": 0, "second": 0, "reachedSecond": 0}
    examples = {}
    for group in groups.values():
        pooled = tuple(map(sum, zip(*(w for w, _ in group), strict=True)))
        shared = policy(masses(pooled), depth, den)
        plans = {w: policy(law, depth, den) for w, law in group}
        common_score = [
            a + b for a, b in zip(common_score, shared[""][:3], strict=True)
        ]
        group_gap = 0
        for w, law in group:
            total += sum(law[""])
            plan = plans[w]
            tied += int(len(plan[""].choices) > 1)
            full_score = [a + b for a, b in zip(full_score, plan[""][:3], strict=True)]
            g = loss(law, plan, shared, den)
            gaps = [a + b for a, b in zip(gaps, g, strict=True)]
            loss_priors += int(sum(g) > 0)
            group_gap += sum(g)
        if group_gap != sum(plan[""].net for plan in plans.values()) - shared[""].net:
            raise ArithmeticError("Pooling identity")
        loss_groups += int(group_gap > 0)
        for key, paths in (
            ("first", ("",)),
            ("second", ("0", "1")),
            ("reachedSecond", ("0", "1")),
        ):
            if depth == 1 and key != "first":
                continue
            for path in paths:
                pair = conflict(group, path, plans, key == "reachedSecond")
                if pair:
                    conflicts[key] += 1
                    examples.setdefault(key, pair)
                    break

    def outcome(score):
        h, c, net = score
        if h * den - c != net:
            raise ArithmeticError("Net utility")
        return {
            "accuracy": Fraction(h, total),
            "checks": Fraction(c, total),
            "net": Fraction(net, total * den),
        }

    if total != 969 * 16 * UNIT or (
        depth == 1 and (any(gaps) or full_score != common_score)
    ):
        raise ArithmeticError("One-observation sufficiency or total mass")
    return {
        "depth": depth,
        "cost": Fraction(1, den),
        "full": outcome(full_score),
        "pooled": outcome(common_score),
        "regret": Fraction(sum(gaps), total * den),
        "lossGroups": loss_groups,
        "lossPriors": loss_priors,
        "regretParts": [Fraction(g, total * den) for g in gaps],
        "rootTies": tied,
        "conflicts": conflicts,
        "examples": examples,
    }


def run():
    groups = defaultdict(list)
    triples = set()
    for w in priors():
        m = moments(w)
        law = masses(w)
        if any(from_moments(m, path) != law[path] for path in PATHS):
            raise ArithmeticError("Moment reconstruction")
        triples.add(m)
        groups[m[:3]].append((w, law))
    if len(triples) != 969:
        raise ArithmeticError("Nonunique moments")
    count = 0
    example = None
    for group in groups.values():
        for (_, a), (_, b) in combinations(group, 2):
            if any(a[p] != b[p] for p in PATHS[:3]):
                raise ArithmeticError("One probe differs")
            if all(a[p] == b[p] for p in PATHS[3:]):
                raise ArithmeticError("Third moment not visible")
        for path in PATHS[3:]:
            pair = conflict(group, path)
            if pair:
                count += 1
                example = example or pair
                break
    return {
        "experiment": "CROSSJACK",
        "priors": len(triples),
        "groups": len(groups),
        "ambiguous": sum(len(g) > 1 for g in groups.values()),
        "reconstructedPaths": len(triples) * len(PATHS),
        "twoProbeStrictAnswerGroups": count,
        "answerExample": example,
        "examplesKey": "zero and one indicate stop and audit for actions, or terminal answer; second is conditional and reachedSecond requires both strict first audits.",
        "parts": ["first", "second", "answer"],
        "rows": [compare(groups, depth, den) for depth, den in product((1, 2), COSTS)],
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, default=str, separators=(",", ":")))
