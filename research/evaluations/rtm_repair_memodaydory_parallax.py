"""PARALLAX. Learn a shared reporting fault using separately sourced truth."""

import json
from fractions import Fraction as Q
from itertools import pairwise, product
from math import ceil, comb

import rtm_repair_memodaydory_twilight as t

RATES = tuple(Q(i, 16) for i in (0, 1, 2, 4, 8))
AUDITS = (0, 1, 2, 4, 8, 16)
AGREE = Q(50, 64)
FIELDS = ("H", "checks", "verification", "net")


def wrong(c):
    """Probability both reports are wrong, given agreement and any true sign."""
    return Q(1 + 48 * c, 50)


def likelihood(n, m):
    """m failures of n audited agreements. Split votes convey no information."""
    if not 0 <= m <= n:
        raise ValueError("inconsistent counts")
    return tuple(comb(n, m) * wrong(c) ** m * (1 - wrong(c)) ** (n - m) for c in RATES)


def agreements(n, method):
    """An existing random pair's agreement status is observed, not imputed."""
    if method == "agree":
        return {n: Q(1)}
    if method == "disagree":
        return {0: Q(1)}
    if method == "random":
        return {a: comb(n, a) * AGREE**a * (1 - AGREE) ** (n - a) for a in range(n + 1)}
    raise ValueError(method)


def outcomes(pair, k):
    """Two agreeing outcomes and pooled split votes in units of 1/64, k=48c."""
    a, b = pair
    plus = tuple((49 - k) * x + (1 + k) * y for x, y in zip(a, b, strict=True))
    minus = tuple((1 + k) * x + (49 - k) * y for x, y in zip(a, b, strict=True))
    return plus, minus, tuple(14 * x for x in t.pool(pair))


def options(pair):
    """Freeze policies before scoring actual c. Each value is affine in c.

    An F prediction can stop or query Z and follow or reverse its sign.
    After split votes the original history-only policy remains optimal.
    The first option skips the reports. Ties favor the free choice.
    """
    base = t.pool(pair)
    skip = t.action(base)
    plans = [None, *product((0, 1, -1), repeat=2)]
    ends = []
    for k in (0, 24):
        pos, neg, split = outcomes(pair, k)
        row = []
        for plan in plans:
            if plan is None:
                events = [(skip, (64 * base[0], 64 * base[1]))]
                verify = 0
            else:
                events = [(plan[0], pos), (plan[1], neg), (skip, split)]
                verify = 64 * base[0]
            h = sum(64 * (n + action * a) for action, (n, a) in events)
            checks = sum(n for action, (n, _) in events if action)
            row.append((h, checks, verify, h - checks - verify))
        ends.append(row)
    return tuple(zip(*ends, strict=True))


def select(options_by_history, mass, belief):
    """Select at the posterior mean and return both endpoints of its payoff."""
    high = 2 * belief.numerator
    low = belief.denominator - high
    totals = [[0] * 4, [0] * 4]
    for choices in options_by_history:
        best = max(choices, key=lambda x: low * x[0][-1] + high * x[1][-1])
        for accum, row in zip(totals, best, strict=True):
            for i, x in enumerate(row):
                accum[i] += x
    return tuple(
        tuple(
            Q(x, 64 * mass * scale)
            for x, scale in zip(row, (128, 1, 1, 128), strict=True)
        )
        for row in totals
    )


def realize(ends, c):
    return tuple((1 - 2 * c) * a + 2 * c * b for a, b in zip(*ends, strict=True))


def mean(values):
    return sum(values) / len(values)


def calibrate(n, freeze):
    """Average conditional payoffs and posterior variance over audit results."""
    samples = []
    mse = Q(0)
    for m in range(n + 1):
        p = likelihood(n, m)
        belief = sum(c * w for c, w in zip(RATES, p, strict=True)) / sum(p)
        mse += sum(w * (c - belief) ** 2 for c, w in zip(RATES, p, strict=True)) / len(
            p
        )
        samples.append((p, freeze(belief)))
    by_rate = []
    for i, c in enumerate(RATES):
        if sum(p[i] for p, _ in samples) != 1:
            raise ArithmeticError("audit normalization")
        rows = [tuple(p[i] * x for x in realize(ends, c)) for p, ends in samples]
        by_rate.append(tuple(map(sum, zip(*rows, strict=True))))
    return mse, by_rate


def recovery(n, gain):
    if not n or gain <= 0:
        return {"recover": None, "profit": None}
    exact = n * t.COST / gain
    return {"recover": ceil(exact), "profit": int(exact) + 1}


def summarize(n, method, calibrated, known):
    weights = agreements(n, method)
    if sum(weights.values()) != 1:
        raise ArithmeticError("agreement law")
    by_rate = []
    for i, c in enumerate(RATES):
        scored = [tuple(p * x for x in calibrated[a][1][i]) for a, p in weights.items()]
        values = dict(zip(FIELDS, map(sum, zip(*scored, strict=True)), strict=True))
        if values["net"] > known[i] or values["net"] != values["H"] - t.COST * (
            values["checks"] + values["verification"]
        ):
            raise ArithmeticError("known-channel bound or cost")
        gain = values["net"] - calibrated[0][1][i][-1]
        by_rate.append({"c": c, **values, "gain": gain})
    averages = {k: mean([row[k] for row in by_rate]) for k in (*FIELDS, "gain")}
    return {
        "method": method,
        "audits": n,
        "mse": sum(p * calibrated[a][0] for a, p in weights.items()),
        **averages,
        **recovery(n, averages["gain"]),
        "by_rate": by_rate,
    }


def study():
    bins, joint, _, scale = t.inputs()
    histories = t.data(bins, joint)
    mass = len(bins) * scale ** (t.N + 2)
    if sum(t.pool(pair)[0] for pair in histories) != mass:
        raise ArithmeticError("history normalization")
    choices = [options(pair) for pair in histories]

    def freeze(belief):
        return select(choices, mass, belief)

    known = [realize(freeze(c), c)[-1] for c in RATES]
    calibrated = [calibrate(n, freeze) for n in range(max(AUDITS) + 1)]
    rows = []
    for n in AUDITS:
        ordered = [
            summarize(n, method, calibrated, known)
            for method in ("agree", "random", "disagree")
        ]
        if ordered[-1]["gain"] or any(
            a["net"] < b["net"] or a["mse"] > b["mse"] for a, b in pairwise(ordered)
        ):
            raise ArithmeticError("information ordering")
        rows.extend(ordered)
    return {
        "study": "PARALLAX",
        "kind": "F",
        "histograms": len(histories),
        "rates": RATES,
        "cost": t.COST,
        "agreement": AGREE,
        "wrong_given_agreement": [wrong(c) for c in RATES],
        "known_net": known,
        "units": "Net deducts report pair and target probe only. Gain compares against zero audits. Recover and profit count independent predictions under a common channel for nonnegative and positive expected gain after audit fees. Null denotes no audits or no gain.",
        "calibration": "Uniform c prior. Estimated c is the posterior mean. Random conditioning uses both audited reports and their original sign. Split votes have constant likelihood.",
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
