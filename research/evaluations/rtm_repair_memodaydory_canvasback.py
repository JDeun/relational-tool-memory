"""CANVASBACK. Exact finite-panel risk of a locally optimal inspection.

R=1 denotes departure from the prior source. In a source-sensitive slot
relabel the two answers so the target is R. A posterior tie keeps the
prior source (0). Ties on net benefit skip inspection. All other slots
have known answers and need no action. The decision uses only that slot's
passive signal and, if requested, its inspection. No inference uses other
slots or the number of realized errors so far.

Uniform fixed-size masks give each slot the same one-slot marginal law,
but different slots are dependent. The DP counts labeled triples of masks
including their completions on the insensitive suffix. Replicas repeat an
entire panel, charging each copy for its own calls. Independent panels
instead draw a fresh triple of masks. Differences are totals per panel,
with one hit worth 64 units and one paid call costing one unit.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, prod
from typing import NamedTuple

TRIPLES = tuple(product(range(2), repeat=3))
VALUE = 64


class Decision(NamedTuple):
    passive: int
    call: int
    replies: tuple[int, int]


def _validate(n, counts, k):
    if n < 1 or len(counts) != 3 or not all(0 <= v <= n for v in (*counts, k)):
        raise ValueError("Invalid panel size or mask counts")


def _weight(n, counts, event):
    return prod(t if active else n - t for t, active in zip(counts, event, strict=True))


def policy(n, counts):
    """For each passive report compare both constants and every reply map."""
    _validate(n, counts, 0)
    out = []
    d, p, e = counts
    for z in (0, 1):
        prior = ((n - d) * (p if z else n - p), d * (n - p if z else p))
        stop = int(prior[1] > prior[0])
        forced = (
            (prior[0] * (n - e), prior[1] * e),
            (prior[0] * e, prior[1] * (n - e)),
        )
        reply = tuple(int(b > a) for a, b in forced)
        improvement = sum(max(pair) for pair in forced) - n * max(prior)
        request = int(VALUE * improvement > n * sum(prior))
        chosen = Decision(stop, request, reply if request else (stop, stop))
        # Independently sum unconditional utility for all rules on z.
        utility = {}
        for ask in (0, 1):
            for a, b in product(range(2), repeat=2):
                if not ask and a != b:
                    continue
                utility[ask, a, b] = sum(
                    _weight(n, counts, (r, u, v)) * (VALUE * ((a, b)[r ^ v] == r) - ask)
                    for r, u, v in TRIPLES
                    if r ^ u == z
                )
        best = max(utility, key=utility.get)
        if (chosen.call, *chosen.replies) != best:
            raise ArithmeticError("Conditional action or tie rule disagrees")
        out.append(chosen)
    return tuple(out)


def increments(decisions):
    changes = {}
    for r, u, v in TRIPLES:
        stop, call, replies = decisions[r ^ u]
        delta = int(replies[r ^ v] == r) - int(stop == r)
        changes[r, u, v] = (delta, call)
    return changes


def finite(n, counts, k):
    """Distribution (hit difference, number paid) -> integer multiplicity."""
    _validate(n, counts, k)
    change = increments(policy(n, counts))
    d, p, e = counts
    states = {(0, 0, 0, 0, 0): 1}
    for i in range(k):
        left = n - i - 1
        nxt = Counter()
        for (x, y, z, h, c), ways in states.items():
            for (r, u, v), (gain, paid) in change.items():
                a, b, t = x + r, y + u, z + v
                if d - left <= a <= d and p - left <= b <= p and e - left <= t <= e:
                    nxt[a, b, t, h + gain, c + paid] += ways
        states = nxt
    joint = Counter()
    for (x, y, z, h, c), ways in states.items():
        completions = comb(n - k, d - x) * comb(n - k, p - y) * comb(n - k, e - z)
        joint[h, c] += ways * completions
    total = prod(comb(n, q) for q in counts)
    if sum(joint.values()) != total:
        raise ArithmeticError("Missing or duplicated mask triples")
    # Linearity of expectation survives within-mask dependence.
    for j in range(2):
        mean_numerator = sum(mass * key[j] for key, mass in joint.items())
        marginal = sum(
            _weight(n, counts, bits) * diff[j] for bits, diff in change.items()
        )
        if mean_numerator * n**3 != total * k * marginal:
            raise ArithmeticError("Expected difference does not match single-slot law")
    return joint


def square(joint):
    """Convolve independent panels while retaining hit/call covariance."""
    rows = tuple(joint.items())
    out = Counter()
    for i, ((h, c), mass) in enumerate(rows):
        out[2 * h, 2 * c] += mass * mass
        for j in range(i):
            (other, calls), ways = rows[j]
            out[h + other, c + calls] += 2 * mass * ways
    if sum(out.values()) != sum(joint.values()) ** 2:
        raise ArithmeticError("Convolution normalization")
    return out


def statistics(joint):
    total = sum(joint.values())

    def one(price):
        low = equal = high = numerator = 0
        for (hit, call), mass in joint.items():
            units = VALUE * hit - price * call
            if units < 0:
                low += mass
            elif units == 0:
                equal += mass
            else:
                high += mass
            numerator += mass * units
        return {
            "loss": Q(low, total),
            "tie": Q(equal, total),
            "gain": Q(high, total),
            "mean": Q(numerator, total * VALUE),
        }

    return {
        "hits": one(0),
        "utility": one(1),
        "meanCalls": Q(sum(c * v for (_, c), v in joint.items()), total),
    }


@cache
def independent_four(key):
    # Complementary source errors can give identical joint laws.
    return statistics(square(square(dict(key))))


def compare(n, counts, k):
    joint = finite(n, counts, k)
    one = statistics(joint)
    copies = statistics({(4 * h, 4 * c): ways for (h, c), ways in joint.items()})
    iid = independent_four(tuple(sorted(joint.items())))
    if one["utility"]["mean"] < 0 or one["hits"]["mean"] < 0:
        raise ArithmeticError("Optimal policy cannot lose in expectation")
    differs = {}
    for metric in ("hits", "utility"):
        for scaled in (copies, iid):
            if (
                scaled[metric]["mean"] != 4 * one[metric]["mean"]
                or scaled["meanCalls"] != 4 * one["meanCalls"]
            ):
                raise ArithmeticError("Replication must scale expectations")
        signs = ("loss", "tie", "gain")
        if any(one[metric][k0] != copies[metric][k0] for k0 in signs):
            raise ArithmeticError("Copying cannot change sign probabilities")
        differs[metric] = any(one[metric][k0] != iid[metric][k0] for k0 in signs)
    return {
        "n": n,
        "drift": counts[0],
        "passiveError": counts[1],
        "inspectionError": counts[2],
        "sensitive": k,
        "policy": [d._asdict() for d in policy(n, counts)],
        "maskTriples": sum(joint.values()),
        "single": one,
        "copies4": copies,
        "independent4": iid,
        "differentIfIndependent": differs,
    }


def study():
    independent_four.cache_clear()
    rows = [
        compare(16, (d, 6, e), k)
        for d, e, k in product((4, 6), (1, 6, 10, 15), (4, 8, 16))
    ]
    summary = {
        "conditions": len(rows),
        "copyChecks": len(rows) * 2,
        "distinctJointLaws": independent_four.cache_info().currsize,
    }
    for metric in ("hits", "utility"):

        def risk(row, metric=metric):
            return row["single"][metric]["loss"]

        def bias(row, metric=metric, risk=risk):
            return row["independent4"][metric]["loss"] - risk(row)

        worst = max(rows, key=risk)
        summary[metric] = {
            "positiveMean": sum(row["single"][metric]["mean"] > 0 for row in rows),
            "possibleLoss": sum(risk(row) > 0 for row in rows),
            "positiveMeanWithLoss": sum(
                row["single"][metric]["mean"] > 0 and risk(row) > 0 for row in rows
            ),
            "largestLossProbability": risk(worst),
            "firstWorst": {
                "drift": worst["drift"],
                "inspectionError": worst["inspectionError"],
                "sensitive": worst["sensitive"],
                "mean": worst["single"][metric]["mean"],
            },
            "differentIfIndependent": sum(
                row["differentIfIndependent"][metric] for row in rows
            ),
            "lowerLossIfIndependent": sum(bias(row) < 0 for row in rows),
            "higherLossIfIndependent": sum(bias(row) > 0 for row in rows),
            "maxAbsoluteLossBias": max(abs(bias(row)) for row in rows),
        }
    return {
        "summary": summary,
        "rows": rows,
        "note": "Changes relative to passive only. Positive means favor inspection. Probability fractions and means are exact. Counts are per 16 slots. Replicas and independent draws report four-panel totals. R is departure from the baseline. Ties keep the baseline and skip optional calls.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
