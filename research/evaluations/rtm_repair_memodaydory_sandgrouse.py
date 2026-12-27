"""SANDGROUSE. Optimal stopping for calibration before a block of questions.

Both error laws have equal prior weight. Only calibration pairs update
their odds. No answer feedback or passive observations carry between
questions. The recursion retains conditional outcomes for both true laws
but uses only posterior averages for every decision.

Integer numerators below share denominator FIRECREST.UNIT * 256**remaining.
The stop branch uses the exact one-question outcome at the current odds.
Buying combines four possible pair outcomes, charging one extra audit.
Fixed budgets independently use the multinomial likelihood table.
"""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_firecrest as f
import rtm_repair_memodaydory_nutcracker as n

LENGTHS = (1, 4, 8, 16, 32, 64, 128, 256)
BUDGET = 8
ARMS = ("none", "fixed", "greedy", "adaptive", "oracle")


class Counts(NamedTuple):
    hits: int
    paid: int
    audits: int

    def score(self, length):
        # A block earns 64 per hit and pays one per paid question or audit.
        return length * (64 * self.hits - self.paid) - self.audits


def scale(remaining):
    return f.UNIT * 256**remaining


def score(pair, odds, length):
    return sum(w * row.score(length) for w, row in zip(odds, pair, strict=True))


@cache
def stop(q, e, odds, remaining):
    rule = f.policy(q, e, odds)
    return tuple(
        Counts(h * 256**remaining, p * 256**remaining, 0)
        for h, p, *_ in (f.outcome(q, e, k, rule) for k in (0, 1))
    )


@cache
def fixed(q, e, count, limit):
    totals = [[0, 0], [0, 0]]
    for masses in f.likelihoods(e, count):
        outcome = stop(q, e, f.ratio(*masses), limit - count)
        for k, row in enumerate(outcome):
            totals[k][0] += masses[k] * row.hits
            totals[k][1] += masses[k] * row.paid
    return tuple(Counts(h, p, count * scale(limit)) for h, p in totals)


def choose(q, e, length, limit=BUDGET):
    laws = tuple(f.noise(e, k) for k in (False, True))

    @cache
    def visit(remaining, odds):
        now = stop(q, e, odds, remaining)
        if not remaining:
            return now, now, now
        children = [
            visit(remaining - 1, f.ratio(odds[0] * a, odds[1] * b))
            for a, b in zip(*laws, strict=True)
        ]

        def buy(branch):
            result = []
            for k, probabilities in enumerate(laws):
                h = p = 0
                audits = scale(remaining)
                for prob, child in zip(probabilities, children, strict=True):
                    row = child[branch][k]
                    h += prob * row.hits
                    p += prob * row.paid
                    audits += prob * row.audits
                result.append(Counts(h, p, audits))
            return tuple(result)

        current = score(now, odds, length)
        # The greedy trigger compares one additional sample then stopping.
        # If it buys, it rechecks that same trigger at the next state.
        greedy = buy(1) if score(buy(0), odds, length) > current else now
        cont = buy(2)
        optimal = cont if score(cont, odds, length) > current else now
        return now, greedy, optimal

    prior = (1, 1)
    none, greedy, adaptive = visit(limit, prior)
    visit.cache_clear()
    plans = [fixed(q, e, k, limit) for k in range(limit + 1)]
    preset = max(plans, key=lambda v: score(v, prior, length))
    oracle = tuple(
        stop(q, e, odds, limit)[i] for i, odds in enumerate(((1, 0), (0, 1)))
    )
    result = dict(zip(ARMS, (none, preset, greedy, adaptive, oracle), strict=True))
    values = {k: score(v, prior, length) for k, v in result.items()}
    if (
        plans[0] != none
        or values["fixed"] < values["none"]
        or values["adaptive"] < max(values["fixed"], values["greedy"])
        or values["adaptive"] > values["oracle"]
    ):
        raise ArithmeticError("inconsistent optimization bounds")
    return result


def metrics(row, oracle, length, limit=BUDGET):
    unit = scale(limit)
    denom = unit * length * 64
    return {
        "hits": F(row.hits, unit),
        "paid": F(row.paid, unit),
        "audits": F(row.audits, unit),
        "net": F(row.score(length), denom),
        "regret": F(oracle.score(length) - row.score(length), denom),
    }


def aggregate(results, length, indices):
    out = {}
    size = len(results) * len(indices)
    for name in ARMS:
        rows = [pair[name][i] for pair in results for i in indices]
        oracle = [pair["oracle"][i] for pair in results for i in indices]

        def total(items):
            return Counts(*(sum(field) for field in zip(*items, strict=True)))

        out[name] = {
            k: v / size for k, v in metrics(total(rows), total(oracle), length).items()
        }
    comparisons = {}
    for name in ("fixed", "greedy"):
        gains = [
            sum(
                pair["adaptive"][i].score(length) - pair[name][i].score(length)
                for i in indices
            )
            for pair in results
        ]
        comparisons[name] = {
            "better": sum(x > 0 for x in gains),
            "tie": gains.count(0),
            "worse": sum(x < 0 for x in gains),
            "meanGain": out["adaptive"]["net"] - out[name]["net"],
        }
    return {"conditions": len(results), "policies": out, "adaptiveVs": comparisons}


def study():
    summary, by_type, examples = {}, {}, {}
    first = dict.fromkeys(("fixed", "greedy", "both"))
    for length in LENGTHS:
        params = tuple(product(f.Q, f.ERRORS))
        results = [choose(q, e, length) for q, e in params]
        avg = aggregate(results, length, (0, 1))
        avg["fixedCounts"] = [
            sum(pair["fixed"][0].audits == k * scale(BUDGET) for pair in results)
            for k in range(BUDGET + 1)
        ]
        summary[str(length)] = avg
        by_type[str(length)] = {
            kind: aggregate(results, length, (i,)) for i, kind in enumerate(n.KINDS)
        }
        both = 0
        for (q, e), pair in zip(params, results, strict=True):
            values = {k: score(v, (1, 1), length) for k, v in pair.items()}
            wins = {k: values["adaptive"] > values[k] for k in ("fixed", "greedy")}
            wins["both"] = all(wins.values())
            both += wins["both"]
            for k, v in wins.items():
                if v and first[k] is None:
                    first[k] = length
            label = (
                "beatsBoth"
                if wins["both"]
                else "tiesBoth"
                if not any(wins.values())
                else None
            )
            if label and label not in examples:
                examples[label] = {
                    "length": length,
                    "priorB": F(q, 16),
                    "paidError": F(e, 16),
                    "average": aggregate([pair], length, (0, 1)),
                    "byType": {
                        kind: aggregate([pair], length, (i,))
                        for i, kind in enumerate(n.KINDS)
                    },
                }
        avg["beatsBoth"] = both
    return {
        "summary": {"byLength": summary, "firstStrict": first},
        "byType": by_type,
        "examples": examples,
        "note": (
            "Hits and paid rates are per question. Audits count pairs per block. "
            "Net subtracts both fees per question. Comparisons in the summary average "
            "the types within each of 30 conditions first. FirstStrict identifies "
            "the first tested length with an improvement in any condition. "
            "FixedCounts indexes budgets 0..8, with fewer pairs preferred at ties. "
            "Oracle knows the type without audit cost."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, default=str, allow_nan=False, separators=(",", ":")
        )
    )
