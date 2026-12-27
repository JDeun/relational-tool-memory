"""GRAYLING. Locate a likely swap or verify one that changes a prediction.

Exact integer mass throughout enumeration. The slow path starts with latent
noises and permutes the realized targets. The decision path instead factors
history likelihoods by pair. Only the selected verification is observed.
"""

import json
from fractions import Fraction as F
from itertools import product
from math import prod
from typing import NamedTuple

GROUPS = (((1, 1), (-1, 1)), ((1, -1), (1, 1)), ((1, -1), (-1, 1)))
SIGNS = (-1, 1)
ROLES = tuple(product(range(2), SIGNS))
QUERIES = tuple(product(SIGNS, repeat=2))
HISTORIES = tuple(product(SIGNS, repeat=6))
RATES = (1, 2, 4)  # eighths
FEE_DEN = 128
STOP = -1
# Role, query, three independent swaps, six target errors, one report.
DEN = len(ROLES) * len(QUERIES) * 8**10


class Belief(NamedTuple):
    roles: tuple
    swaps: tuple  # per role and index, unnormalized joint mass


def belief(history, p):
    """Integrate both possible assignments inside each two-event group."""
    if len(history) != 6 or not set(history) <= set(SIGNS) or not 0 <= p <= 8:
        raise ValueError("invalid history or swap numerator")
    roles, swaps = [], []
    for sensor, polarity in ROLES:
        pairs = []
        for j, group in enumerate(GROUPS):
            clean = tuple(polarity * x[sensor] for x in group)
            observed = history[2 * j : 2 * j + 2]
            pairs.append(
                tuple(
                    prior
                    * prod(
                        7 if u == v else 1 for u, v in zip(observed, order, strict=True)
                    )
                    for prior, order in ((8 - p, clean), (p, clean[::-1]))
                )
            )
        total = prod(sum(pair) for pair in pairs)
        roles.append(total)
        swaps.append(tuple(total // (a + b) * b for a, b in pairs))
    return Belief(tuple(roles), tuple(swaps))


def forward(p):
    """Independent raw event enumeration with noise sampled before the swap."""
    buckets = {h: [] for h in HISTORIES}
    for sensor, polarity in ROLES:
        for errors in HISTORIES:
            weight = 7 ** errors.count(1)
            noisy = [
                group[i][sensor] * polarity * errors[2 * j + i]
                for j, group in enumerate(GROUPS)
                for i in (0, 1)
            ]
            for mask in product((0, 1), repeat=3):
                row = tuple(
                    noisy[2 * j + (mask[j] ^ i)] for j in range(3) for i in (0, 1)
                )
                mass = weight * p ** sum(mask) * (8 - p) ** (3 - sum(mask))
                buckets[row].append((sensor, polarity, mask, mass))
    return buckets


class Case(NamedTuple):
    initial: tuple  # mass by target sign, including the common report denominator
    reports: tuple  # group, report no/yes, target negative/positive
    swapped: tuple  # mass with actual swap, before observing any report


def condition(prior, query):
    target = tuple(int(query[i] * polarity > 0) for i, polarity in ROLES)
    initial = tuple(
        8 * sum(m for m, y in zip(prior.roles, target, strict=True) if y == b)
        for b in (0, 1)
    )
    totals = tuple(
        tuple(
            sum(row[j] for row, y in zip(prior.swaps, target, strict=True) if y == b)
            for b in (0, 1)
        )
        for j in range(3)
    )
    # yes: 7*swap + 1*ordinary. no: 1*swap + 7*ordinary.
    reports = []
    for shifted in totals:
        yes = tuple(initial[b] // 8 + 6 * shifted[b] for b in (0, 1))
        no = tuple(initial[b] - yes[b] for b in (0, 1))
        reports.append((no, yes))
    return Case(initial, tuple(reports), tuple(8 * sum(row) for row in totals))


def independent_case(atoms, query):
    initial = [0, 0]
    swapped = [0] * 3
    branches = [[[0, 0] for _ in range(2)] for _ in range(3)]
    for sensor, polarity, mask, mass in atoms:
        b = int(polarity * query[sensor] > 0)
        initial[b] += 8 * mass
        for j, bad in enumerate(mask):
            swapped[j] += 8 * bad * mass
            for report in (0, 1):
                branches[j][report][b] += mass * (7 if report == bad else 1)
    return Case(
        tuple(initial),
        tuple(tuple(map(tuple, branch)) for branch in branches),
        tuple(swapped),
    )


class Outcome(NamedTuple):
    hit: int
    paid: int
    fixed: int
    lost: int
    found: int

    def net(self):
        return self.hit * FEE_DEN - self.paid


def predict(mass):
    return int(mass[1] >= mass[0])


def outcome(case, j):
    if j == STOP:
        return Outcome(max(case.initial), 0, 0, 0, 0)
    if j not in (0, 1, 2):
        raise ValueError("invalid verification")
    old = predict(case.initial)
    hit = fixed = lost = 0
    for branch in case.reports[j]:
        new = predict(branch)
        hit += branch[new]
        if new != old:
            fixed += branch[new]
            lost += branch[old]
    if hit - max(case.initial) != fixed - lost or fixed < lost:
        raise ArithmeticError("repair accounting mismatch")
    return Outcome(hit, sum(case.initial), fixed, lost, case.swapped[j])


def policies(case):
    base = outcome(case, STOP)
    checks = [outcome(case, j) for j in range(3)]
    total = sum(case.initial)
    uncertainty = [v * (total - v) for v in case.swapped]
    choices = {
        "gain": max(range(3), key=lambda j: checks[j].hit),
        "likely": max(range(3), key=case.swapped.__getitem__),
        "uncertain": max(range(3), key=uncertainty.__getitem__),
        **{f"fixed{j}": j for j in range(3)},
    }
    selected = {"stop": (STOP, base)}
    for name, j in choices.items():
        selected[name + "_always"] = (j, checks[j])
        selected[name + "_gated"] = (
            (j, checks[j]) if checks[j].net() > base.net() else (STOP, base)
        )
    optimal = max((STOP, 0, 1, 2), key=lambda j: outcome(case, j).net())
    if selected["gain_gated"][0] != optimal:
        raise ArithmeticError("wrong ranking or cost tie")
    return selected


def combined(rows):
    return Outcome(*(sum(v) for v in zip(*rows, strict=True)))


def record(summary, indices):
    hit, paid, fixed, lost, found = summary
    if sum(indices) != paid or not 0 <= found <= paid <= DEN:
        raise ArithmeticError("invalid billing")
    return {
        "hit": str(F(hit, DEN)),
        "paid": str(F(paid, DEN)),
        "net": str(F(summary.net(), DEN * FEE_DEN)),
        "fixed": str(F(fixed, DEN)),
        "lost": str(F(lost, DEN)),
        "changed": str(F(fixed + lost, DEN)),
        "fixed_if_paid": str(F(fixed, paid)) if paid else None,
        "lost_if_paid": str(F(lost, paid)) if paid else None,
        "found": str(F(found, DEN)),
        "swapped_if_paid": str(F(found, paid)) if paid else None,
        "by_index": [str(F(value, DEN)) for value in indices],
    }


def witness(history, query, case, decisions):
    n = sum(case.initial)
    return {
        "history": history,
        "query": query,
        "initial": SIGNS[predict(case.initial)],
        "swapped": [str(F(v, n)) for v in case.swapped],
        "gain": [str(F(outcome(case, j).hit - max(case.initial), n)) for j in range(3)],
        "after_no_yes": [[SIGNS[predict(v)] for v in path] for path in case.reports],
        "picks": {
            k: v[0]
            for k, v in decisions.items()
            if k in ("gain_gated", "likely_always", "uncertain_always")
        },
    }


def analyze(p):
    buckets = forward(p)
    actions, indices = {}, {}
    examples, strict_examples = {}, {}
    mass = contexts = 0
    for history in HISTORIES:
        prior = belief(history, p)
        for query in QUERIES:
            case = condition(prior, query)
            if case != independent_case(buckets[history], query):
                raise ArithmeticError("latent and factored calculations disagree")
            mass += sum(case.initial)
            contexts += 1
            decisions = policies(case)
            for name, (idx, result) in decisions.items():
                actions.setdefault(name, []).append(result)
                counts = indices.setdefault(name, [0, 0, 0])
                if idx != STOP:
                    counts[idx] += result.paid
            chosen, value = decisions["gain_gated"]
            for heuristic in ("likely", "uncertain"):
                if (
                    chosen == STOP
                    or value.net() <= decisions[heuristic + "_gated"][1].net()
                ):
                    continue
                if heuristic not in examples:
                    examples[heuristic] = witness(history, query, case, decisions)
                ranked = case.swapped
                if heuristic == "uncertain":
                    ranked = tuple(v * (value.paid - v) for v in ranked)
                if heuristic not in strict_examples and ranked[chosen] < max(ranked):
                    strict_examples[heuristic] = witness(
                        history, query, case, decisions
                    )
    if mass != DEN:
        raise ArithmeticError("probability does not sum to one")
    scores = {name: combined(values) for name, values in actions.items()}
    for result in scores.values():
        if result.hit - scores["stop"].hit != result.fixed - result.lost:
            raise ArithmeticError("unbalanced answer changes")

    def contrast(names):
        best = max(scores[name].net() for name in names)
        gap = scores["gain_gated"].net() - best
        if gap < 0:
            raise ArithmeticError("suboptimal gain policy")
        return {
            "best": [name for name in names if scores[name].net() == best],
            "net": str(F(best, DEN * FEE_DEN)),
            "gap": str(F(gap, DEN * FEE_DEN)),
            "strict": gap > 0,
        }

    others = [name for name in scores if not name.startswith("gain_")]
    return {
        "contexts": contexts,
        "latent_atoms": sum(map(len, buckets.values())),
        "arms": {name: record(v, indices[name]) for name, v in scores.items()},
        "comparators": contrast(others),
        "including_forced_gain": contrast(others + ["gain_always"]),
        "examples": examples,
        "strict_ranking_examples": strict_examples,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "results": {str(F(p, 8)): analyze(p) for p in RATES},
                "price": str(F(1, FEE_DEN)),
                "groups": GROUPS,
                "note": "Scores weight each history by its generative probability and each new query uniformly. The verification channel reports the actual swap with accuracy 7/8. Indices start at 0 and -1 means stop. A tied prediction uses +1. A tied price stops. The lowest index wins equal verification scores.",
                "metrics": "Fixed and lost are unconditional probabilities relative to the unverified answer. Found is the probability of checking a truly swapped pair. Uncertainty uses posterior Bernoulli variance. Gated variants check only on strict net benefit at the chosen position. The main comparator set includes stop, both heuristics and all fixed positions with and without gating.",
                "checks": "History likelihoods factor by group. A second computation enumerates hidden roles, six independent noise signs, swaps and both possible verification reports. No joint report of unselected positions is supplied.",
            },
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
