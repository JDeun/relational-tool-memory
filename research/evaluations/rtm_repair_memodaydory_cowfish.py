"""COWFISH. Exact two-tool design when two sensors may share a source."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

PRIORS = ((6, 1, 1), (1, 1, 1), (1, 1, 6), (3, 2, 3))
FEES = (Q(), Q(1, 16), Q(1, 8), Q(1, 4))
STATES = tuple(product((0, 1), repeat=4))
PROBES = tuple((r, a, r ^ a, t, b, t ^ b) for r, a, t, b in STATES)
NEGATIVE = tuple((a, b, r ^ a, t ^ b) for r, a, t, b in STATES)
STOP = (-1, -1, -1)
TREES = (STOP, *product(range(6), range(-1, 6), range(-1, 6)))
# Delta = i/2, P(h) = P(r) P(t | r) P(a) P(b), prior denominator 64.
WEIGHTS = tuple(
    tuple((i if r == t else 2 - i) * 3 ** (2 - a - b) for r, a, t, b in STATES)
    for i in range(3)
)
DEN = 64 * 8**2


@cache
def leaves(tree):
    if tree == STOP:
        return ((),)
    first, zero, one = tree
    out = []
    for x, next_cmd in enumerate((zero, one)):
        prefix = ((first, x),)
        if next_cmd == -1:
            out.append(prefix)
        else:
            out.extend(prefix + ((next_cmd, y),) for y in (0, 1))
    return tuple(out)


@cache
def likelihood(path):
    """Joint integer masses of path and hidden state, with denominator DEN."""
    factors = [8 ** (2 - len(path))] * len(STATES)
    for cmd, bit in path:
        for j, truth in enumerate(PROBES):
            factors[j] *= 7 if bit == truth[cmd] else 1
    rows = tuple(
        tuple(w * f for w, f in zip(weights, factors, strict=True))
        for weights in WEIGHTS
    )
    if any(x + z != 2 * y for x, y, z in zip(*rows, strict=True)):
        raise ArithmeticError("not affine in delta")
    return rows


def mean(prior):
    return Q(prior[1] + 2 * prior[2], 2 * sum(prior))


class Posterior(NamedTuple):
    mass: Q
    beliefs: tuple
    delta: Q


@cache
def posterior(prior, path):
    # Only actual commands and replies enter this likelihood.
    w = tuple(p * sum(row) for p, row in zip(prior, likelihood(path), strict=True))
    total = sum(w)
    return Posterior(Q(total, DEN * sum(prior)), tuple(Q(v, total) for v in w), mean(w))


class Leaf(NamedTuple):
    hits: int
    calls: int
    mass: int
    answers: tuple


@cache
def terminal(delta, path):
    """A fresh tool's predictive distribution depends only on mean delta."""
    lo, _, hi = likelihood(path)
    k, d = delta.numerator, delta.denominator
    w = tuple((d - k) * x + k * y for x, y in zip(lo, hi, strict=True))
    total = sum(w)
    predictions = []
    hits = 0
    for j in range(4):
        neg = sum(v for v, t in zip(w, NEGATIVE, strict=True) if t[j])
        predictions.append(1 if 2 * neg <= total else -1)
        hits += max(neg, total - neg)
    return Leaf(hits, len(path) * total, total, tuple(predictions))


@cache
def one_tool(delta):
    out = []
    for tree in TREES:
        hits = calls = mass = 0
        for path in leaves(tree):
            v = terminal(delta, path)
            hits += v.hits
            calls += v.calls
            mass += v.mass
        if mass != DEN * delta.denominator:
            raise ArithmeticError("incomplete command tree")
        out.append((tree, hits, calls))
    return tuple(out)


class Policy(NamedTuple):
    tree: tuple
    hits: Q
    calls: Q
    net: Q


@cache
def best_next(delta, fee):
    # The full posterior matters for learning; with only one more tool the
    # posterior mean suffices. Optimize with integer comparisons even at ties.
    d = DEN * delta.denominator
    tree, h, c = min(
        one_tool(delta),
        key=lambda row: (
            row[2] * fee.numerator - row[1] * fee.denominator,
            row[2],
            row[0],
        ),
    )
    return Policy(tree, Q(h, d), Q(c, d), Q(h, d) - fee * Q(c, d))


class Value(NamedTuple):
    first: Policy
    variance: Q
    next_hits: Q
    next_calls: Q
    next_net: Q
    total: Q


def assess(prior, fee, entry):
    tree, h, c = entry
    delta = mean(prior)
    den = DEN * delta.denominator
    first = Policy(tree, Q(h, den), Q(c, den), Q(h, den) - fee * Q(c, den))
    variance = hits = calls = weighted = Q()
    for path in leaves(tree):
        post = posterior(prior, path)
        if post.mass != Q(terminal(delta, path).mass, den):
            raise ArithmeticError("posterior predictive marginal mismatch")
        nxt = best_next(post.delta, fee)
        variance += post.mass * (post.delta - delta) ** 2
        weighted += post.mass * post.delta
        hits += post.mass * nxt.hits
        calls += post.mass * nxt.calls
    if weighted != delta:
        raise ArithmeticError("posterior mean failed martingale check")
    net = hits - fee * calls
    return Value(first, variance, hits, calls, net, first.net + net)


def peak(pool, key):
    high = max(map(key, pool))
    return [v for v in pool if key(v) == high]


def choose(pool):
    return min(pool, key=lambda v: (v.first.calls, v.first.tree))


def describe(prior, fee, chosen):
    paths = []
    for path in leaves(chosen.first.tree):
        post = posterior(prior, path)
        paths.append(
            {
                "transcript": path,
                "probability": post.mass,
                "posterior": post.beliefs,
                "mean": post.delta,
                "answers": terminal(mean(prior), path).answers,
                "next": best_next(post.delta, fee)._asdict(),
            }
        )
    return {
        "first": chosen.first._asdict(),
        "variance": chosen.variance,
        "next_hits": chosen.next_hits,
        "next_calls": chosen.next_calls,
        "next_net": chosen.next_net,
        "total": chosen.total,
        "paths": paths,
    }


def study(prior, fee):
    delta = mean(prior)
    rows = [assess(prior, fee, entry) for entry in one_tool(delta)]
    immediate = peak(rows, lambda v: v.first.net)
    varied = peak(immediate, lambda v: v.variance)
    farsighted = peak(immediate, lambda v: v.next_net)
    joint = peak(rows, lambda v: v.total)
    plain = choose(immediate)
    second = choose(farsighted)
    both = choose(joint)
    if plain.first != best_next(delta, fee):
        raise ArithmeticError("single-tool tie ordering")
    sacrifice = both.total - second.total
    if sacrifice < 0 or (sacrifice > 0) != all(
        v.first.net < plain.first.net for v in joint
    ):
        raise ArithmeticError("immediate tie audit")
    return {
        "prior": prior,
        "mean": delta,
        "fee": fee,
        "trees": len(rows),
        "counts": {
            "immediate": len(immediate),
            "max_variance": len(varied),
            "max_next": len(farsighted),
            "joint": len(joint),
        },
        "immediate_variance_range": [
            min(v.variance for v in immediate),
            max(v.variance for v in immediate),
        ],
        "selected": {
            name: describe(prior, fee, choose(pool))
            for name, pool in (
                ("plain", immediate),
                ("variance", varied),
                ("next", farsighted),
                ("joint", joint),
            )
        },
        "joint_minus_plain": both.total - plain.total,
        "best_immediate_tie_gain": second.total - plain.total,
        "joint_minus_best_immediate": sacrifice,
        "joint_immediate_loss": plain.first.net - both.first.net,
        "minimum_required_immediate_loss": plain.first.net
        - max(v.first.net for v in joint),
        "variance_tie_next_loss_range": [
            second.next_net - max(v.next_net for v in varied),
            second.next_net - min(v.next_net for v in varied),
        ],
        "classification": "sacrifice_required"
        if sacrifice > 0
        else "tie_selection_sufficient"
        if second.total > plain.total
        else "plain_sufficient",
    }


def audit():
    if len(set(TREES)) != 295:
        raise ArithmeticError("missing trees")
    rows = [study(prior, fee) for prior, fee in product(PRIORS, FEES)]
    return {
        "rows": rows,
        "case_indices": {
            key: [i for i, row in enumerate(rows) if row["classification"] == key]
            for key in (
                "sacrifice_required",
                "tie_selection_sufficient",
                "plain_sufficient",
            )
        },
        "note": "Indices start at zero. Trees are first, after 0, after 1. -1 stops. Variance and next-value criteria are restricted to immediate optimizers. Next-tool wiring is fresh. All values are exact.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )
