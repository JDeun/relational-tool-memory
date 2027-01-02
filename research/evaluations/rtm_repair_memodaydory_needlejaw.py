"""NEEDLEJAW. Information and immediate utility of adaptive inspection trees.

The observed outcome is the ordered transcript of actual commands and noisy
bits. Predictions, rewards and latent states are absent from that alphabet.
Every single-bit marginal is fixed. After such a bit, repeating it or skipping
on both branches retains no regime information. A different single bit is
correlated with it in the shared component only, and either first report
changes its conditional probability relative to independence. XOR is always
zero under sharing and has positive probability of one under independence,
even conditional on either noisy first report. The nondegenerate reporting
channel preserves these differences. A first XOR already separates worlds.
"""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

import rtm_repair_memodaydory_pikeperch as p

FEE = Q(1, 8)
KEEP = Q(7, 8)
EMPTY = (p.STOP,) * 3


def trees():
    yield EMPTY
    yield from product(p.COMMANDS, p.OPTIONS, p.OPTIONS)


def leaves(tree):
    first, zero, one = tree
    if first == p.STOP:
        if tree != EMPTY:
            raise ValueError("unreachable continuation")
        yield ()
        return
    for z, second in enumerate((zero, one)):
        start = ((first, z),)
        if second == p.STOP:
            yield start
        else:
            for y in (0, 1):
                yield start + ((second, y),)


def uninformative(tree):
    first, zero, one = tree
    return tree == EMPTY or (
        first in (0, 1, 2) and all(c in (p.STOP, first) for c in (zero, one))
    )


def kernel(lam, path):
    """Joint mass of each hidden state and one observed transcript."""
    weights = p.prior(lam)
    raw = weights
    for c, z in path:
        raw = p.observe(raw, c, z)
    den = sum(weights) * 8 ** len(path)
    return tuple(Q(w, den) for w in raw)


def component(path, shared):
    """Independent prior-component path law, with fresh errors on repeats."""
    total = Q()
    for s, a, b in product((0, 1), repeat=3):
        if shared:
            mass = Q(3 - s * 2, 4) if s == a == b else Q()
        else:
            mass = Q(3 ** (3 - s - a - b), 64)
        truth = (s, a, b, s ^ a, s ^ b)
        total += mass * prod(Q(7 if truth[c] == z else 1, 8) for c, z in path)
    return total


def distribution(tree, lam):
    law = {}
    for path in leaves(tree):
        mass = sum(kernel(lam, path))
        if mass != (1 - lam) * component(path, False) + lam * component(path, True):
            raise ArithmeticError("transcript law")
        law[path] = mass
    if sum(law.values()) != 1:
        raise ArithmeticError("missing transcript mass")
    return law


def distance(left, right):
    return (
        sum(
            abs(left.get(k, Q()) - right.get(k, Q()))
            for k in left.keys() | right.keys()
        )
        / 2
    )


def utility(tree, old):
    """One answer policy fitted to the 7:1 predictive law, never to truth."""
    predictive = KEEP * old + (1 - KEEP) * (1 - old)
    hits = calls = Q()
    realized = [Q(), Q()]
    for path in leaves(tree):
        joint = kernel(predictive, path)
        correct, answer = p.terminal(joint, 4)
        hits += correct
        calls += len(path) * sum(joint)
        # Audit by scoring those same four answers separately in both regimes.
        for j, actual in enumerate((old, 1 - old)):
            for w, truth in zip(kernel(actual, path), p.TARGETS, strict=True):
                count = sum(x == y for x, y in zip(answer, truth, strict=True))
                realized[j] += w * (count - FEE * len(path))
    net = hits - FEE * calls
    if net != KEEP * realized[0] + (1 - KEEP) * realized[1]:
        raise ArithmeticError("predictive utility")
    return {
        "hits": hits,
        "calls": calls,
        "net": net,
        "stay_net": realized[0],
        "change_net": realized[1],
    }


def categories(tree):
    first, zero, one = tree
    if first == p.STOP:
        return ("stop",)
    tags = ["starts_single" if first < 3 else "starts_xor"]
    if zero == one == p.STOP:
        tags.append("one_single" if first < 3 else "one_xor")
    elif p.STOP in (zero, one):
        tags.append("conditional_skip")
        tags.append("skip_after_zero" if zero == p.STOP else "skip_after_one")
    if first < 3 and zero == one == first:
        tags.append("repeated_single")
    if first < 3 and zero == one and zero in (0, 1, 2) and zero != first:
        tags.append("two_distinct_singles")
    if zero != one and p.STOP not in (zero, one):
        tags.append("adaptive_second_paid")
    return tuple(tags)


def summarize(rows):
    tv = [r["tv"] for r in rows]
    return {
        "count": len(rows),
        "zero": tv.count(0),
        "min_tv": min(tv),
        "max_tv": max(tv),
        "tv_values": sorted(set(tv)),
    }


def optimize(rows, old):
    key = str(old)
    peak = max(r["utility"][key]["net"] for r in rows)
    optimal = [r for r in rows if r["utility"][key]["net"] == peak]
    most = max(r["tv"] for r in rows)
    informative = [r for r in rows if r["tv"] == most]
    best = max(r["utility"][key]["net"] for r in informative)
    return {
        "predictive_lambda": KEEP * old + (1 - KEEP) * (1 - old),
        "best_net": peak,
        "optimal_trees": [r["tree"] for r in optimal],
        "optimal_information": summarize(optimal),
        "best_net_at_max_tv": best,
        "min_net_loss_at_max_tv": peak - best,
        "best_trees_at_max_tv": [
            r["tree"] for r in informative if r["utility"][key]["net"] == best
        ],
    }


def study():
    rows = []
    groups = {}
    for tree in trees():
        left, right = (distribution(tree, lam) for lam in p.RATES)
        tv = distance(left, right)
        if (tv == 0) != uninformative(tree):
            raise ArithmeticError("information criterion")
        row = {
            "tree": tree,
            "tv": tv,
            "utility": {str(old): utility(tree, old) for old in p.RATES},
        }
        rows.append(row)
        for group in categories(tree):
            groups.setdefault(group, []).append(row)
    if (
        len({r["tree"] for r in rows}) != 1 + 5 * 6**2
        or sum(r["tv"] == 0 for r in rows) != 1 + 3 * 2**2
    ):
        raise ArithmeticError("tree count")
    summary = summarize(rows)
    return {
        "summary": summary,
        "max_tv_trees": [r["tree"] for r in rows if r["tv"] == summary["max_tv"]],
        "categories": {k: summarize(v) for k, v in groups.items()},
        "by_old_lambda": {str(old): optimize(rows, old) for old in p.RATES},
        "rows": rows,
        "fee": FEE,
        "keep": KEEP,
        "proof": __doc__,
        "note": "Tree entries are first command, continuation after 0, continuation after 1. -1 stops. Category filters may overlap. Two distinct singles denotes one fixed ordered pair. Utility includes both paid probes when reached, and uses four individual majority signs with positive ties. All exact net optimizers are retained.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
