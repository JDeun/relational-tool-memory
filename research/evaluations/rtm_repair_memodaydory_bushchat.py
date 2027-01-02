"""BUSHCHAT. Learn a common transition of unsigned reliability.

Within-period agreement has probability (1+t^2)/2. After one current
sign, posterior reliability is that sign times the conditional second
moment. With opposite commands, buying is optimal exactly when this
moment exceeds |2q-1| + 1/32. On every such purchase both possible
responses override the prior in the direction of the calibrated signal.
We sum both orientations together because the latent signs are symmetric.
"""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb

LAWS = ("keep", "redraw", "swap")
LINKS = (((2, 0), (0, 2)), ((1, 1), (1, 1)), ((0, 2), (2, 0)))
MAG = (1, 3)
# Numerators over 32 for two observations disagreeing or agreeing.
PAIR = ((15, 7), (17, 25))
ARMS = ("posterior", "mode", "uniform", "keep", "redraw", "oracle")
DEN = 1024
UNIT = 64 * 64 * 15
FEE = F(1, 64)


def signed(magnitude, observations):
    """Average independent observations at both possible latent signs."""
    total = 0
    for sign in (-1, 1):
        mass = 1
        for y in observations:
            mass *= 4 + y * sign * magnitude
        total += mass
    return F(total, 2 * 8 ** len(observations))


def likelihood(law, old, now):
    return sum(
        w * signed(MAG[i], old) * signed(MAG[j], now) / 4
        for i, row in enumerate(LINKS[law])
        for j, w in enumerate(row)
    )


def cells(law):
    values = []
    for a, b in product(PAIR, repeat=2):
        raw = sum(
            w * a[i] * b[j]
            for i, row in enumerate(LINKS[law])
            for j, w in enumerate(row)
        )
        if raw % 4:
            raise ArithmeticError("inexact cell")
        values.append(raw // 4)
    if sum(values) != DEN or values[1] != values[2]:
        raise ArithmeticError("bad agreement table")
    return tuple(values)


def audit():
    for law in range(3):
        table = cells(law)
        for old in product((-1, 1), repeat=2):
            a = int(old[0] == old[1])
            for now in product((-1, 1), repeat=2):
                b = int(now[0] == now[1])
                if likelihood(law, old, now) * 4 * DEN != table[2 * a + b]:
                    raise ArithmeticError("signed likelihood mismatch")
            for now in ((1,), (-1,)):
                if likelihood(law, old, now) != F(sum(PAIR[a]), 256):
                    raise ArithmeticError("single sign was informative")


def moment(law, a):
    """Numerator over 32 times the sum of past likelihood weights."""
    return sum(
        w * PAIR[a][i] * MAG[j] ** 2
        for i, row in enumerate(LINKS[law])
        for j, w in enumerate(row)
    )


MOMENTS = tuple(tuple(moment(law, a) for law in range(3)) for a in (0, 1))


def plan(weights):
    """Largest purchased distance |16q-8| per past agreement state."""
    result = []
    for a, coeff in enumerate(MOMENTS):
        numerator = sum(w * x for w, x in zip(weights, coeff, strict=True))
        unit = sum(weights) * sum(PAIR[a])
        # numerator > unit*(4*distance + 1). Subtract one for strictness.
        result.append(min(7, (numerator - unit - 1) // (4 * unit)))
    return tuple(result)


@cache
def payoff(action, law):
    hits = paid = 0
    for a, limit in enumerate(action):
        mass = sum(PAIR[a])
        for q in range(1, 16):
            if abs(q - 8) <= limit:
                paid += 64 * mass
                hits += 32 * mass + MOMENTS[a][law]
            else:
                hits += 4 * mass * max(q, 16 - q)
    return hits, paid


def mode(weights):
    return weights.index(max(weights))


def training(n, current):
    """Group equal off-diagonal likelihoods while summing all four counts.

    Bucket key is the two decisions needed downstream, not the true law.
    For the one-bit rule sum all histories before taking the posterior mode.
    """
    if current == 1:
        # Every signed history has identical likelihood under the three laws.
        return 1, {(0, plan((1, 1, 1))): [1, 1, 1]}, [1, 0, 0], None
    if current != 2:
        raise ValueError("expected one or two current reports")
    tables = tuple(cells(k) for k in range(3))
    single = [[0, 0, 0] for _ in range(n + 1)]
    buckets = {}
    rows = 0
    for a in range(n + 1):
        for d in range(n - a + 1):
            middle = n - a - d
            # The two off-diagonal probabilities are identical for each law.
            multiplicity = (
                comb(n, a)
                * comb(n - a, d)
                * sum(comb(middle, b) for b in range(middle + 1))
            )
            rows += middle + 1
            weights = tuple(x**a * y**middle * z**d for x, y, _, z in tables)
            dest = buckets.setdefault((mode(weights), plan(weights)), [0, 0, 0])
            for k, w in enumerate(weights):
                mass = multiplicity * w
                dest[k] += mass
                single[a + d][k] += mass
    den = DEN**n
    one = [0] * 3
    for i, s in enumerate(single):
        for k, (x, _, _, z) in enumerate(tables):
            expected = comb(n, i) * (x + z) ** i * (DEN - x - z) ** (n - i)
            if s[k] != expected:
                raise ArithmeticError("one-bit marginal mismatch")
        j = mode(s)
        one[j] += s[j]
    if rows != comb(n + 3, 3) or any(
        sum(v[k] for v in buckets.values()) != den for k in range(3)
    ):
        raise ArithmeticError("bad training normalization")
    return den, buckets, one, rows


def payback(cost, gain):
    if gain <= 0:
        return None
    ratio = cost / gain
    return -(-ratio.numerator // ratio.denominator)


def score(h, p, scale):
    return {"hits": F(h, scale), "paid": F(p, scale), "net": F(64 * h - p, 64 * scale)}


def evaluate(n, current):
    den, buckets, one, rows = training(n, current)
    pure = [plan([int(k == j) for j in range(3)]) for k in range(3)]
    uniform = plan((1, 1, 1))
    accuracy = [sum(v[k] for (j, _), v in buckets.items() if k == j) for k in range(3)]
    cost = (2 + current) * n * FEE
    result = {
        "fourCellRows": rows,
        "trainingCost": cost,
        "map": F(sum(accuracy), 3 * den),
        "mapByLaw": [F(x, den) for x in accuracy],
        "oneBitMap": F(sum(one), 3 * den) if current == 2 else None,
        "oneBitByLaw": [F(x, den) for x in one] if current == 2 else None,
    }
    for transfer in ("same", "reversed"):
        by_law = {}
        for k, label in enumerate(LAWS):
            true = k if transfer == "same" else 2 - k
            totals = [[0, 0] for _ in ARMS]
            for (best, post), weights in buckets.items():
                choices = (post, pure[best], uniform, pure[0], pure[1], pure[true])
                for target, choice in zip(totals, choices, strict=True):
                    h, p = payoff(choice, true)
                    target[0] += weights[k] * h
                    target[1] += weights[k] * p
            metrics = {
                arm: score(h, p, den * UNIT)
                for arm, (h, p) in zip(ARMS, totals, strict=True)
            }
            if any(v["net"] > metrics["oracle"]["net"] for v in metrics.values()):
                raise ArithmeticError("oracle exceeded")
            by_law[label] = metrics
        means = {
            arm: {
                metric: sum(v[arm][metric] for v in by_law.values()) / 3
                for metric in ("net", "hits", "paid")
            }
            for arm in ARMS
        }
        gain = means["posterior"]["net"] - means["uniform"]["net"]
        result[transfer] = {
            "means": means,
            "byTrainingLaw": by_law,
            "gain": gain,
            "questions": payback(cost, gain),
        }
    return result


def study():
    audit()
    details, summary = {}, {}
    for current, n in product((1, 2), (1, 4, 16, 64)):
        key = f"{current}/{n}"
        row = evaluate(n, current)
        details[key] = row
        summary[key] = {
            "map": row["map"],
            "oneBitMap": row["oneBitMap"],
            **{
                kind: {item: row[kind][item] for item in ("gain", "questions")}
                for kind in ("same", "reversed")
            },
        }
    return {
        "summary": summary,
        "details": details,
        "lawOrder": LAWS,
        "signedAgreement": True,
        "oneCurrentUninformative": True,
        "cellProbabilities": [[F(x, DEN) for x in cells(k)] for k in range(3)],
        "note": (
            "Keys are current reports per training tool / tools. Cell order DD, DA, AD, AA "
            "uses disagreement D and agreement A, past first. One-bit accuracy requires two current "
            "reports. Reversal exchanges keep and swap. Questions is the ceiling for mean gain to "
            "cover all training reports, null for nonpositive gain. Fresh test histories are common "
            "costs. The oracle knows the law only."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
