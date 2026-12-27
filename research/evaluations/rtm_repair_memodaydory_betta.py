"""BETTA. Estimate a tool's change rate in the presence of device drift.

Write u=1-2p, v=1-2r, a=(3/4)^2 and b=a^2. X has mean a*u*v. On a
single tool the device's actual change G appears again in Y, so X*Y
has mean b*u irrespective of r. Attribution requires the same G in
both products, not an independent device draw for each measurement.

An estimator based on n signs with attenuation c is (1-mean/c)/2.
Since each sign squares to one, with B response units and B/2 or B/4
independent tools the unclipped risks are
 MSE_X  = (r*u)^2 + (1/a^2 - u^2*v^2)/(2*B),
 MSE_XY = (1/b^2 - u^2)/B.
Thus XY has strictly smaller unclipped MSE iff
 B*(r*u)^2 > 1/b^2 - 1/(2*a^2) - u^2*(1-v^2/2).
For r=0 or p=1/2 this is impossible; otherwise the right side divided
by (r*u)^2 is the strict break-even budget. Clipping is evaluated
separately and cannot alter the side of 1/2 or whether a tie occurs.
"""

import json
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod
from typing import NamedTuple

A = Q(3, 4) ** 2
B = A * A
RATES = tuple(Q(i, 8) for i in range(9))
BUDGETS = (32, 128, 512)
SIGNS = (-1, 1)


def responses(old_tool, old_device, change, drift, errors):
    current_tool = old_tool * change
    current_device = old_device * drift
    h = old_tool * old_device * errors[0]
    n = current_tool * current_device * errors[1]
    y = old_device * errors[2] * current_device * errors[3]
    return h * n, y


def verify_identity():
    checked = 0
    for l, d, f, g in product(SIGNS, repeat=4):
        means = [0, 0]
        for errors in product(SIGNS, repeat=4):
            x, y = responses(l, d, f, g, errors)
            if x != f * g * errors[0] * errors[1] or x * y != f * prod(errors):
                raise ArithmeticError("polarity cancellation failed")
            weight = 7 ** errors.count(1)
            means[0] += weight * x
            means[1] += weight * x * y
            checked += 1
        if [Q(v, 8**4) for v in means] != [A * f * g, B * f]:
            raise ArithmeticError("incorrect independent noise factors")
    return checked


class Moments(NamedTuple):
    mean: Q
    second: Q


class Sampling(NamedTuple):
    raw: Moments
    clipped: Moments
    below: Q
    tie: Q
    above: Q


@cache
def sampling(n, c, sign_mean):
    """Integrate the exact binomial distribution of the count of negative signs."""
    if n < 1 or not 0 < c <= 1 or abs(sign_mean) > 1:
        raise ValueError("invalid sampling design")
    neg = (1 - sign_mean) / 2
    numerator, den = neg.numerator, neg.denominator
    total = den**n
    scale = 2 * n * c.numerator
    first = second = cut = cut2 = 0
    side = [0, 0, 0]
    choose = 1
    for k in range(n + 1):
        mass = choose * numerator**k * (den - numerator) ** (n - k)
        value = n * c.numerator - (n - 2 * k) * c.denominator
        capped = min(scale, max(0, value))
        first += mass * value
        second += mass * value**2
        cut += mass * capped
        cut2 += mass * capped**2
        key = 0 if value * 2 < scale else 2 if value * 2 > scale else 1
        side[key] += mass
        choose = choose * (n - k) // (k + 1)
    if sum(side) != total:
        raise ArithmeticError("binomial probabilities lost mass")
    return Sampling(
        Moments(Q(first, total * scale), Q(second, total * scale**2)),
        Moments(Q(cut, total * scale), Q(cut2, total * scale**2)),
        *(Q(v, total) for v in side),
    )


class Score(NamedTuple):
    raw_bias: Q
    raw_mse: Q
    clipped_bias: Q
    clipped_mse: Q
    tie: Q
    wrong: Q | None
    direction_loss: Q | None


def score(data, p):
    def risk(m):
        return m.second - 2 * p * m.mean + p * p

    wrong = None if p == Q(1, 2) else data.above if p < Q(1, 2) else data.below
    loss = None if wrong is None else wrong + data.tie / 2
    row = Score(
        data.raw.mean - p,
        risk(data.raw),
        data.clipped.mean - p,
        risk(data.clipped),
        data.tie,
        wrong,
        loss,
    )
    if not 0 <= row.clipped_mse <= row.raw_mse:
        raise ArithmeticError("invalid projection risk")
    return row


def compare(p, r, budget):
    if budget <= 0 or budget % 4:
        raise ValueError("budget must be positive and divisible by four")
    u, v = 1 - 2 * p, 1 - 2 * r
    x = score(sampling(budget // 2, A, A * u * v), p)
    xy = score(sampling(budget // 4, B, B * u), p)
    noise_x = (1 / A**2 - u * u * v * v) / 2
    noise_xy = 1 / B**2 - u * u
    bias = r * u
    if (x.raw_bias, xy.raw_bias, x.raw_mse, xy.raw_mse) != (
        bias,
        0,
        bias * bias + noise_x / budget,
        noise_xy / budget,
    ):
        raise ArithmeticError("risk formula mismatch")
    threshold = (noise_xy - noise_x) / bias**2 if bias else None
    if (threshold is not None and budget > threshold) != (xy.raw_mse < x.raw_mse):
        raise ArithmeticError("wrong break-even condition")
    return {"p": p, "r": r, "x": x, "xy": xy, "strict_above_budget": threshold}


def decimal(value):
    if value is None:
        return None
    with localcontext() as ctx:
        ctx.prec = 20
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def summarize(rows, metric):
    active = [r for r in rows if getattr(r["x"], metric) is not None]
    x = [getattr(r["x"], metric) for r in active]
    xy = [getattr(r["xy"], metric) for r in active]
    gaps = [a - b for a, b in zip(x, xy, strict=True)]

    def witness(i):
        return {
            "p": active[i]["p"],
            "r": active[i]["r"],
            "x_minus_xy": decimal(gaps[i]),
        }

    return {
        "count": len(gaps),
        "xy_better": sum(g > 0 for g in gaps),
        "equal": gaps.count(0),
        "x_better": sum(g < 0 for g in gaps),
        "mean_x": decimal(sum(x) / len(x)),
        "mean_xy": decimal(sum(xy) / len(xy)),
        "largest_gain": witness(gaps.index(max(gaps))),
        "largest_loss": witness(gaps.index(min(gaps))),
    }


def report(budget):
    rows = [compare(p, r, budget) for p, r in product(RATES, repeat=2)]

    def summary(group):
        return {
            k: summarize(group, k) for k in ("raw_mse", "clipped_mse", "direction_loss")
        }

    def compact(row):
        return {k: decimal(v) for k, v in row._asdict().items()}

    return {
        "budget": budget,
        "tools_x": budget // 2,
        "tools_xy": budget // 4,
        "overall": summary(rows),
        "by_drift": {
            str(r): summary([row for row in rows if row["r"] == r]) for r in RATES
        },
        "by_true_direction": {
            key: summarize(
                [r for r in rows if sign * (2 * r["p"] - 1) > 0], "direction_loss"
            )
            for key, sign in (("trust", -1), ("reverse", 1))
        },
        "rows": [
            {**row, "x": compact(row["x"]), "xy": compact(row["xy"])} for row in rows
        ],
    }


def audit():
    return {
        "verified_identities": verify_identity(),
        "attenuation_x": A,
        "attenuation_xy": B,
        "results": [report(b) for b in BUDGETS],
        "proof": __doc__,
        "note": "Arithmetic and comparisons are exact before decimal export. Means weight eligible grid cells equally. Direction loss is wrong plus half the tie probability, shared by raw and clipped estimates. Null direction loss excludes true p=1/2. A null break-even threshold means XY never has smaller raw MSE.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )
