"""MOUSEBIRD: buy calibrations before a delayed first-record correction."""

import json
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_greenbul as g

EPSILONS = (Q(0), Q(1, 16), Q(1, 4), Q(1, 2))
PRICE = Q(1, g.PRICE_DENOM)


@dataclass(frozen=True)
class Policy:
    kind: int | None = None
    children: tuple = ()

    def next(self, report):
        return self.children[g.SIGNS.index(report)]


STOP = Policy()


def split(weights, kind, recorded, error):
    """Disjoint sub-distributions for a correct vs inverted first entry."""
    a, b = error.numerator, error.denominator
    return tuple(
        tuple(f * v for v in g.update(weights, kind, x))
        for x, f in ((recorded, b - a), (-recorded, a))
    )


def solve(parts, left, error, first=True):
    """Share all choices across both hidden cases until the first entry is revealed."""
    # Stopping reveals the true first sign. Only then may the two answers differ.
    best = Q(sum(g.decide(w)[1] for w in parts))
    policy = STOP
    if left:
        cost = PRICE * sum(map(sum, parts))
        for kind in g.KINDS:
            children = []
            value = Q(0)
            for x in g.SIGNS:
                if first:
                    nxt = split(parts[0], kind, x, error)
                else:
                    nxt = tuple(g.update(w, kind, x) for w in parts)
                child, tree = solve(nxt, left - 1, error, False)
                children.append(tree)
                value += child
            value = value / (32 * (error.denominator if first else 1)) - cost
            if value > best:
                best, policy = value, Policy(kind, tuple(children))
    return best, policy


def follow(weights, tree, error, first=True):
    """Score a fixed policy on actual receipts, traversing recorded-sign branches."""
    if tree.kind is None:
        return Q(g.decide(weights)[1]), Q(0)
    hits = Q(0)
    checks = Q(sum(weights))
    flips = ((1, 1 - error), (-1, error)) if first else ((1, Q(1)),)
    for actual in g.SIGNS:
        updated = g.update(weights, tree.kind, actual)
        for sign, p in flips:
            if not p:
                continue
            h, k = follow(updated, tree.next(actual * sign), error, False)
            hits += p * h / 32
            checks += p * k / 32
    return hits, checks


def batches(left):
    # Stop precedes continuation at each prefix. Lower kind breaks other ties.
    yield STOP
    if left:
        for j in g.KINDS:
            for suffix in batches(left - 1):
                yield Policy(j, (suffix, suffix))


def value(weights, tree, error):
    hits, checks = follow(weights, tree, error)
    return hits - PRICE * checks


def sensitivity(weights, tree):
    """Mass whose second/third action depends on the first recorded sign."""
    if tree.kind is None:
        return Q(0), Q(0), Q(0)
    a, b = tree.children
    if a.kind != b.kind:
        return Q(sum(weights)), Q(0), Q(0)
    if a.kind is None:
        return Q(0), Q(0), Q(0)
    # Both worlds bought the same second event. Marginalize the first receipt
    # completely; the shared second receipt still depends on the latent state.
    third = sum(
        Q(sum(g.update(weights, a.kind, x)), 32)
        for x in g.SIGNS
        if a.next(x).kind != b.next(x).kind
    )
    return Q(0), Q(third), Q(sum(weights))


def ordinary(reports):
    w = (1,) * len(g.STATES)
    for j, x in enumerate(reports):
        w = g.update(w, j, x, ordinary=True)
    return w


def compare(records, error):
    totals = {k: [Q(0)] * 5 for k in ("adaptive", "trust", "batch")}
    total = sum(sum(w) for w, _, _ in records)
    for w, trust, batch in records:
        optimum, adaptive = solve((w,), g.BUDGET, error)
        for name, tree in (("adaptive", adaptive), ("trust", trust), ("batch", batch)):
            hits, checks = follow(w, tree, error)
            v = hits - PRICE * checks
            assert v <= optimum
            if name == "adaptive":
                assert v == optimum
            if name == "batch":
                assert v == value(w, tree, Q(0))
            if not error and name != "batch":
                assert v == Q(g.plan(w, g.BUDGET)[0], g.PRICE_DENOM * 32**g.BUDGET)
            row = (hits, checks, *sensitivity(w, tree))
            totals[name] = [i + j for i, j in zip(totals[name], row, strict=True)]
    results = {}
    for name, counts in totals.items():
        h, k, second, third, shared = (u / total for u in counts)
        assert third <= shared <= 1 - second
        results[name] = {
            "accuracy": h,
            "checks": k,
            "net": h - PRICE * k,
            "second": second,
            "third": third,
            "shared_second": shared,
            "actual_second": error * second,
            "actual_third": error * third,
        }
    assert not (results["batch"]["second"] or results["batch"]["third"])
    return results


def study():
    records = []
    for reports in product(g.SIGNS, repeat=3):
        w = ordinary(reports)
        _, trust = solve((w,), g.BUDGET, Q(0))
        # A fixed schedule cannot exploit the corrupted first sign. Its value
        # is independent of the error after the mandatory terminal correction.
        batch = max(batches(g.BUDGET), key=lambda t: value(w, t, Q(0)))
        records.append((w, trust, batch))
    assert sum(sum(w) for w, _, _ in records) == len(g.STATES) * 32**3
    return {str(e): compare(records, e) for e in EPSILONS}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
