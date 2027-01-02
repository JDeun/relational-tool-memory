"""SHEARWATER. Exact value of delaying the B probability read.

The B probe observes a noisy bit. The B read observes its Bernoulli
parameter. A probe response can change the distribution of that parameter.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

ERRORS = (1, 6, 10, 15)
DISTRIBUTIONS = ((1, 1, 1), (1, 6, 1), (3, 1, 3), (6, 1, 1), (1, 1, 6))
COSTS = (0, 1, 4, 8)
PROBES = ("source", "A", "B")
ACTIONS = ("skip", *PROBES)
ORDERS = ("readFirst", "neverRead", "probeFirst")
DEN = 8 * 4 * 2 * 16


@cache
def joint(q, a, h, b, action):
    """Rows are replies, columns are answers. Each table sums to DEN."""
    table = [[0, 0] for _ in range(1 if action == "skip" else 2)]
    for source, u, v in product((0, 1), repeat=3):
        weight = (q if source else 8 - q) * (a if u else 4 - a) * (b if v else 2 - b)
        answer = (u, v)[source]
        if action == "skip":
            table[0][answer] += 16 * weight
        else:
            bit = (source, u, v)[PROBES.index(action)]
            error = h if action == "source" else 2
            table[bit][answer] += (16 - error) * weight
            table[1 - bit][answer] += error * weight
    if sum(map(sum, table)) != DEN:
        raise ArithmeticError("incomplete joint law")
    return tuple(map(tuple, table))


def pooled(rows):
    """Sum over the unknown B probability before predicting the answer."""
    return tuple(map(sum, zip(*rows, strict=True)))


def optimal(hits, den):
    """Maximize hit mass less inspection cost. Order breaks exact ties."""
    return max(ACTIONS, key=lambda k: 64 * hits[k] - den * (k != "skip"))


def outcome(hits, checks, reads, den, c):
    """All three inputs are masses out of den. Costs are in sixty-fourths."""
    return {
        "value": Q(64 * hits - checks - c * reads, 64 * den),
        "hits": Q(hits, den),
        "probeProbability": Q(checks, den),
        "readProbability": Q(reads, den),
        "expectedActions": Q(checks + reads, den),
    }


@cache
def tables(q, a, h, weights):
    """Cache the cost-independent sufficient statistics for the three orders."""
    den = DEN * sum(weights)
    immediate = []
    read_hits = read_checks = 0
    direct = {k: 0 for k in ACTIONS}
    branches = {}
    for b, weight in enumerate(weights):
        hits = {k: sum(map(max, joint(q, a, h, b, k))) for k in ACTIONS}
        chosen = optimal(hits, DEN)
        immediate.append(chosen)
        read_hits += weight * hits[chosen]
        if chosen != "skip":
            read_checks += weight * DEN
    for k in ACTIONS:
        options = []
        for bit in range(1 if k == "skip" else 2):
            # Retain joint mass, not just the prior frequency of b. For
            # the B probe this is precisely the response-specific update.
            rows = tuple(
                tuple(w * x for x in joint(q, a, h, b, k)[bit])
                for b, w in enumerate(weights)
            )
            combined = pooled(rows)
            direct[k] += max(combined)
            options.append((rows, combined))
        if sum(sum(total) for _, total in options) != den:
            raise ArithmeticError("inconsistent response masses")
        if k != "skip":
            branches[k] = tuple(options)
    never = optimal(direct, den)
    return den, tuple(immediate), read_hits, read_checks, never, direct[never], branches


def after_probe(branches, c):
    """Choose separately after each reply. On a tie omit the B read."""
    hits = reads = 0
    decisions = []
    for rows, combined in branches:
        mass = sum(combined)
        gain = sum(map(max, rows)) - max(combined)
        buy = 64 * gain > c * mass
        hits += max(combined) + gain * buy
        reads += mass * buy
        decisions.append(buy)
    return hits, reads, tuple(decisions)


def details(branches, c):
    """Conditional diagnostics indexed by the observed response."""
    result = []
    for rows, total in branches:
        mass = sum(total)
        result.append(
            {
                "posteriorB": tuple(Q(sum(row), mass) for row in rows),
                "answerWithoutRead": int(total[1] > total[0]),
                "answersIfRead": tuple(int(y > n) for n, y in rows),
                "netReadGain": Q(sum(map(max, rows)) - max(total), mass) - Q(c, 64),
            }
        )
    return result


def evaluate(q, a, h, weights, c):
    """q/8, a/4, source error h/16, B read cost c/64."""
    if (
        q not in range(1, 8)
        or a not in range(5)
        or h not in ERRORS
        or weights not in DISTRIBUTIONS
        or c not in COSTS
    ):
        raise ValueError("outside the registered grid")
    den, actions, rhits, rchecks, never, nhits, branches = tables(q, a, h, weights)
    read = {"actionsByB": actions, **outcome(rhits, rchecks, den, den, c)}
    skip = {"action": never, **outcome(nhits, den if never != "skip" else 0, 0, den, c)}
    candidates = {k: after_probe(branches[k], c) for k in PROBES}

    def preference(k):
        # Exactly one probe for all three candidates. Prefer fewer expected
        # actions, then the first candidate in source, A, B order.
        hits, reads, _ = candidates[k]
        return 64 * hits - c * reads, -reads

    best = max(PROBES, key=preference)
    hits, reads, decisions = candidates[best]
    probe = {
        "action": best,
        "readByReply": decisions,
        **outcome(hits, den, reads, den, c),
    }
    margin = probe["value"] - max(read["value"], skip["value"])
    if (reads == 0 and probe["value"] > skip["value"]) or (
        reads == den and probe["value"] > read["value"]
    ):
        raise ArithmeticError("nonadaptive probe plan not covered by comparator")
    if c == 0 and read["value"] < max(skip["value"], probe["value"]):
        raise ArithmeticError("free information reduced optimal utility")
    return {
        "input": {
            "q": Q(q, 8),
            "a": Q(a, 4),
            "error": Q(h, 16),
            "weights": weights,
            "cost": Q(c, 64),
        },
        "readFirst": read,
        "neverRead": skip,
        "probeFirst": probe,
        "margin": margin,
        "conditional": 0 < reads < den,
    }


def summarize(rows):
    wins = [r for r in rows if r["margin"] > 0]
    return {
        "conditions": len(rows),
        "probeBetterBoth": len(wins),
        "probeBetterBothConditional": sum(r["conditional"] for r in wins),
        "probeTiedBestAlternative": sum(r["margin"] == 0 for r in rows),
        "probeWorse": sum(r["margin"] < 0 for r in rows),
        "winsByProbe": {
            k: sum(r["probeFirst"]["action"] == k for r in wins) for k in PROBES
        },
        "conditional": sum(r["conditional"] for r in rows),
        "maxMargin": max(r["margin"] for r in rows),
        "minMargin": min(r["margin"] for r in rows),
        "meanValue": {k: sum(r[k]["value"] for r in rows) / len(rows) for k in ORDERS},
    }


def witness(row):
    params = row["input"]
    q, a, h, c = (
        int(params[k] * scale)
        for k, scale in (("q", 8), ("a", 4), ("error", 16), ("cost", 64))
    )
    branches = tables(q, a, h, params["weights"])[-1]
    return {**row, "replyDetails": details(branches[row["probeFirst"]["action"]], c)}


def study():
    rows = [
        evaluate(*args)
        for args in product(range(1, 8), range(5), ERRORS, DISTRIBUTIONS, COSTS)
    ]
    examples = {
        "maxMargin": witness(max(rows, key=lambda row: row["margin"])),
        "minMargin": witness(min(rows, key=lambda row: row["margin"])),
    }
    for action in PROBES:
        selected = [r for r in rows if r["probeFirst"]["action"] == action]
        if selected:
            examples[action] = witness(max(selected, key=lambda row: row["margin"]))
    return {
        "summary": summarize(rows),
        "byCost": {
            str(Q(c, 64)): summarize(
                [r for r in rows if r["input"]["cost"] == Q(c, 64)]
            )
            for c in COSTS
        },
        "examples": examples,
        "note": (
            "Margin is probe-first net value minus the better of read-first and never-read. "
            "B probabilities are ordered 0,1/2,1 and replies 0,1. Among equal net values prefer fewer expected actions, then source,A,B. "
            "A B probe reports its noisy bit. PosteriorB is the distribution of the B probability given the chosen probe response."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
