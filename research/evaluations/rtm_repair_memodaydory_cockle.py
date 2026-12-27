"""COCKLE. Paid follow-ups after two positive A reports and k negative B reports.

The two hidden signs persist for the entire pair. Only new probes are charged.
A positive guess wins a tie between the two terminal labels. Policy ties are
broken in the order stop, B, A and then recursively within each response.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

SIGNS = (1, -1)
PAIRS = tuple(product(SIGNS, repeat=2))
ACTUAL = Q(1, 2)
MODELS = {"forced": Q(1), "independent": Q(), "partial": ACTUAL}
PRICES = (Q(1, 64), Q(1, 16), Q(1, 8))


def normalize(weights):
    total = sum(weights.values())
    if not total:
        raise ValueError("impossible conditioning event")
    return {s: p / total for s, p in weights.items() if p}


def latent(q, k):
    """Conditional law of (mechanism, A, B) by generating the old reports."""
    weights = {}
    for a, b in PAIRS:
        likelihood = Q(7 if a == 1 else 1, 8) ** 2 * Q(7 if b == -1 else 1, 8) ** k
        weights[False, a, b] = (1 - q) * likelihood / 4
        if a == b:
            weights[True, a, b] = q * likelihood / 2
    return normalize(weights)


def beliefs(law):
    return {
        "shared": sum((p for (s, _, _), p in law.items() if s), Q()),
        "equal": sum((p for (_, a, b), p in law.items() if a == b), Q()),
        "B_positive": sum((p for (_, _, b), p in law.items() if b == 1), Q()),
    }


def oracle_A(law):
    """Limit of observing A alone, conditional on already purchased B reports.

    Infinitely many independent A probes identify A almost surely. Given A,
    these observations carry no further information about B or the mechanism.
    The ceiling here is for accuracy only, with no cost attributed to the oracle.
    """
    out = {"B_hits": Q(), "mechanism_hits": Q(), "given_A": {}}
    for a in SIGNS:
        subset = {s: p for s, p in law.items() if s[1] == a}
        mass = sum(subset.values())
        info = beliefs(normalize(subset))
        out["given_A"][str(a)] = {"probability": mass, **info}
        for key, name in (("B_positive", "B_hits"), ("shared", "mechanism_hits")):
            out[name] += mass * max(info[key], 1 - info[key])
    return out


def posterior(q, da, db):
    """Filter using signed report counts. Common evidence factors cancel."""
    weights = {
        (a, b): (1 + q * a * b) * Q(7) ** ((a == 1) * da + (b == 1) * db)
        for a, b in PAIRS
    }
    return normalize(weights)


def solve(q, da, db, price, left):
    law = posterior(q, da, db)
    positive = sum(p for (_, b), p in law.items() if b == 1)
    best = max(positive, 1 - positive)
    policy = 1 if positive >= Q(1, 2) else -1
    if left:
        for slot, probe in ((1, "B"), (0, "A")):
            value = -price
            branches = []
            for report in SIGNS:
                prob = sum(
                    p * Q(7 if signs[slot] == report else 1, 8)
                    for signs, p in law.items()
                )
                net, child = solve(
                    q,
                    da + report * (slot == 0),
                    db + report * (slot == 1),
                    price,
                    left - 1,
                )
                value += prob * net
                branches.append(child)
            if value > best:
                best, policy = value, (probe, *branches)
    return best, policy


@cache
def trees(left):
    """Every deterministic policy, in tie order, positive child first."""
    if left == 0:
        return SIGNS
    children = trees(left - 1)
    return SIGNS + tuple(product(("B", "A"), children, children))


@cache
def paths(tree, a, b):
    """Integer counts for a fixed truth and 8x8 equiprobable noise outcomes.

    Unused outcomes are marginalized. Only reached nodes count as payments.
    """
    hits = na = nb = 0
    for e, f in product(SIGNS, repeat=2):
        weight = (7 if e == 1 else 1) * (7 if f == 1 else 1)
        node = tree
        for noise in (e, f):
            if isinstance(node, int):
                break
            if node[0] == "A":
                na += weight
                sign = a
            else:
                nb += weight
                sign = b
            node = node[1 if sign * noise == 1 else 2]
        if not isinstance(node, int):
            raise TypeError("expected a terminal guess after at most two probes")
        hits += weight * (node == b)
    return hits, na, nb


def score(tree, law, price):
    hits, na, nb = Q(), Q(), Q()
    for (_, a, b), p in law.items():
        correct, count_a, count_b = paths(tree, a, b)
        hits += p * correct / 64
        na += p * count_a / 64
        nb += p * count_b / 64
    cost = (na + nb) * price
    return {
        "hits": hits,
        "A": na,
        "B": nb,
        "checks": na + nb,
        "cost": cost,
        "net": hits - cost,
    }


def comparison(k, price, truth):
    scores = {}
    for name, q in MODELS.items():
        assumed = latent(q, k)
        net, policy = solve(q, 2, -k, price, 2)
        # Independent full enumeration checks the optimum AND tie handling.
        brute = max(trees(2), key=lambda t: score(t, assumed, price)["net"])
        if brute != policy or score(brute, assumed, price)["net"] != net:
            raise ArithmeticError("Bellman versus complete policy enumeration")
        scores[name] = {
            "first": "stop" if isinstance(policy, int) else policy[0],
            "policy": policy,
            "assumed_net": net,
            "actual": score(policy, truth, price),
        }
    reference = scores["partial"]["actual"]["net"]
    for row in scores.values():
        gap = reference - row["actual"]["net"]
        if gap < 0:
            raise ArithmeticError("true-law optimum")
        row["regret"] = gap
    return scores


def study():
    rows = {}
    for k in range(4):
        truth = latent(ACTUAL, k)
        info = beliefs(truth)
        # With A++ already seen, the probability of B+ is 37/50.
        # Each additional B- multiplies the likelihood of B- relative to B+ by 7.
        t = 7**k
        if info != {
            "shared": Q(49 + t, 74 + 26 * t),
            "equal": Q(3, 2) * Q(49 + t, 74 + 26 * t),
            "B_positive": Q(37, 37 + 13 * t),
        }:
            raise ArithmeticError("latent posterior")
        known = oracle_A(truth)
        if not (known["B_hits"] < 1 and known["mechanism_hits"] < 1):
            raise ArithmeticError("A-only identification")
        rows[str(k)] = {
            "beliefs": info,
            "A_oracle": known,
            "prices": {str(p): comparison(k, p, truth) for p in PRICES},
        }
    return {
        "cases_by_B_negative_count": rows,
        "policies_checked_per_model": len(trees(2)),
        "tree_order": ["probe", "positive", "negative"],
        "terminal": "guess B, ties positive",
        "ordering": ["stop", "B", "A"],
        "actual_shared_prior": ACTUAL,
        "old_cost_excluded": True,
        "oracle": "A known exactly after old reports, accuracy only",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
