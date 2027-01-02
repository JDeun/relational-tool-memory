"""FIRECREST. Learn a change in binary error dependence from paired audits.

The four error cells use denominator 256. Within each period the counts
are multinomial. Group proportional likelihood pairs without dropping
their sampling masses. Current-rule selection uses only the assumed flip
prior and these two likelihoods. Actual regimes enter only the evaluation
weights and the oracle. Integer units carry exact joint masses until the
final rational averages. A paid question signal and an audit pair each
cost 1/64, but audit cost is amortized separately.
"""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb, gcd

import rtm_repair_memodaydory_nutcracker as n

Q = (3, 5, 7, 9, 11, 13)
ERRORS = (2, 5, 8, 11, 14)
COUNTS = (0, 1, 2, 4, 8)
REGIMES = ("retained", "reversed")
METRICS = ("hits", "paid", "changed", "net", "regret")
UNIT = 4096 * 64


def ratio(a, b):
    factor = gcd(a, b)
    return a // factor, b // factor


def noise(e, overlap):
    both = min(6, e) * 16 if overlap else 6 * e
    return 256 - (6 + e) * 16 + both, e * 16 - both, 96 - both, both


@cache
def likelihoods(e, count):
    """Aggregate count outcomes by exact likelihood ratio, including zeros."""
    laws = (noise(e, False), noise(e, True))
    buckets = {}
    for a in range(count + 1):
        for b in range(count - a + 1):
            for c in range(count - a - b + 1):
                d = count - a - b - c
                factor = comb(count, a) * comb(count - a, b) * comb(count - a - b, c)
                u, v = (factor * x**a * y**b * z**c * w**d for x, y, z, w in laws)
                bucket = buckets.setdefault(ratio(u, v), [0, 0])
                bucket[0] += u
                bucket[1] += v
    if [sum(col) for col in zip(*buckets.values(), strict=True)] != [256**count] * 2:
        raise ArithmeticError("incomplete multinomial")
    return tuple(map(tuple, buckets.values()))


def posterior(old, current, flip4):
    """Posterior odds for independent vs overlapping. Reset if impossible."""
    a, b = old
    x, y = current
    left = ((4 - flip4) * a + flip4 * b) * x
    right = (flip4 * a + (4 - flip4) * b) * y
    if not (left or right):
        return ratio(x, y), True
    return ratio(left, right), False


@cache
def evidence(e, count, flip4, history=8):
    """Each regime weights both past types equally. Index by current type."""
    buckets = {}
    reset = [0, 0]
    for old, fresh in product(likelihoods(e, history), likelihoods(e, count)):
        odds, fallback = posterior(old, fresh, flip4)
        masses = buckets.setdefault(odds, [0] * 4)
        for change, cur in product((0, 1), repeat=2):
            mass = old[cur ^ change] * fresh[cur]
            masses[2 * change + cur] += mass
            if fallback:
                reset[change] += mass
    den = 2 * 256 ** (history + count)
    if any(sum(row[k] + row[k + 1] for row in buckets.values()) != den for k in (0, 2)):
        raise ArithmeticError("incomplete joint history")
    return den, tuple(buckets.items()), tuple(reset)


@cache
def laws(q, e):
    return tuple(n.law(q, e, kind) for kind in n.KINDS)


@cache
def integer_laws(q, e):
    return tuple(tuple((x * 4096).numerator for x in row) for row in laws(q, e))


def policy(q, e, odds):
    """Apply the conditional Bayes rule in units of unnormalized mass."""
    left, right = odds
    cells = tuple(
        left * a + right * b for a, b in zip(*integer_laws(q, e), strict=True)
    )
    rule = []
    for i in (0, 2):
        a, b, c, d = cells[i : i + 2] + cells[i + 4 : i + 6]
        gain = max(a, c) + max(b, d) - max(a + b, c + d)
        if 64 * gain > a + b + c + d:
            rule.append(2 + 2 * int(c > a) + int(d > b))
        else:
            rule.append(int(c + d > a + b))
    return tuple(rule)


@cache
def outcome(q, e, cur, rule):
    cells = laws(q, e)[cur]
    # NUTCRACKER evaluates both opposite commands and checks direct routing
    # against a one-hot source write on every possible observation.
    record = n.evaluate(cells, rule, n.policy(cells, passive=True))
    optimal = n.evaluate(cells, n.policy(cells), n.policy(cells, passive=True))
    metrics = (
        record.hits,
        record.paid,
        record.changed,
        record.net,
        optimal.net - record.net,
    )
    if metrics[-1] < 0 or any(UNIT % x.denominator for x in metrics):
        raise ArithmeticError("inexact or infeasible score")
    return tuple(int(x * UNIT) for x in metrics)


def pair(q, e, count, flip4, history=8):
    den, groups, reset = evidence(e, count, flip4, history)
    totals = [[0] * len(METRICS) for _ in REGIMES]
    for odds, weights in groups:
        rule = policy(q, e, odds)
        for cur in (0, 1):
            values = outcome(q, e, cur, rule)
            for change in (0, 1):
                mass = weights[2 * change + cur]
                for k, value in enumerate(values):
                    totals[change][k] += value * mass
    return {
        name: {
            **{k: F(v, den * UNIT) for k, v in zip(METRICS, totals[i], strict=True)},
            "reset": F(reset[i], den),
        }
        for i, name in enumerate(REGIMES)
    }


def means(rows):
    return {k: sum(v[k] for v in rows) / len(rows) for k in rows[0]}


def controls():
    result = {}
    for label in ("passive", "independent", "oracle"):
        rows = []
        for q, e, cur in product(Q, ERRORS, (0, 1)):
            law = laws(q, e)[cur if label == "oracle" else 0]
            rule = n.policy(law, passive=label == "passive")
            rows.append(
                dict(
                    zip(
                        METRICS,
                        (F(v, UNIT) for v in outcome(q, e, cur, rule)),
                        strict=True,
                    )
                )
            )
        result[label] = means(rows)
    return result


def assess(count, flip4, refs):
    rows = [pair(q, e, count, flip4) for q, e in product(Q, ERRORS)]
    result = {}
    for regime in REGIMES:
        stats = means([row[regime] for row in rows])
        if stats["net"] + stats["regret"] != refs["oracle"]["net"]:
            raise ArithmeticError("oracle mismatch")
        result[regime] = {
            **stats,
            "vsPassive": stats["net"] - refs["passive"]["net"],
            "vsIndependent": stats["net"] - refs["independent"]["net"],
        }
    result["worstMeanRegret"] = max(result[r]["regret"] for r in REGIMES)
    return result


def payback(count, gain):
    cost = count * n.FEE
    if not count:
        return 0
    if gain <= 0:
        return None
    quotient = cost / gain
    return -(-quotient.numerator // quotient.denominator)


def study():
    refs = controls()
    rows, summary = {}, {}
    for count in COUNTS:
        options = {str(F(k, 4)): assess(count, k, refs) for k in range(5)}
        risk = min(v["worstMeanRegret"] for v in options.values())
        best = [k for k, v in options.items() if v["worstMeanRegret"] == risk]
        if count == 0:
            base = options[best[0]]
        for v in options.values():
            gains = {r: v[r]["net"] - base[r]["net"] for r in REGIMES}
            gains["both"] = min(gains.values())
            v["vsZero"] = {
                k: {"gain": g, "questions": payback(count, g)} for k, g in gains.items()
            }
        rows[str(count)] = options
        chosen = options[best[0]]
        summary[str(count)] = {
            "bestFlipPriors": best,
            "worstMeanRegret": risk,
            "auditCost": count * n.FEE,
            "vsZero": chosen["vsZero"],
            "net": {k: chosen[k]["net"] for k in REGIMES},
        }
    return {
        "summary": {
            "byCurrentPairs": summary,
            "casesPerRegime": len(Q) * len(ERRORS) * 2,
            "directAgreement": True,
        },
        "controlsBothRegimes": refs,
        "byCountAndFlipPrior": rows,
        "note": (
            "Each average covers six source priors, five paid error rates and two equally likely "
            "past types. The lowest tied flip prior supplies the summary and zero-pair reference. "
            "Questions are the least integer to cover the audit cost using mean net gain. Null means "
            "no recovery. Both uses the smaller gain. Eight historical pairs are sunk. The direct "
            "identity assumes exactly read opposite commands."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
