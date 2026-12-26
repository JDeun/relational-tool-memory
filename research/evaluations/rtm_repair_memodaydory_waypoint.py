"""WAYPOINT. Learn how much to trust a sign from independent duplicate reports."""

import json
from fractions import Fraction as Q
from functools import cache
from math import comb

import rtm_repair_memodaydory_twilight as t

SIZES = (0, 1, 2, 4, 8, 16, 32)
METHODS = ("posterior", "known", "naive", "skip")
FIELDS = ("net", "verification")
HALF = Q(1, 2)


def calibration(n, m, rates=t.RATES):
    """Return the posterior mean and P(m disagreements | r) for every r."""
    if not 0 <= m <= n:
        raise ValueError("invalid count")
    prob = [2 * r * (1 - r) for r in rates]
    likelihood = [comb(n, m) * p**m * (1 - p) ** (n - m) for p in prob]
    mean = sum(w * r for w, r in zip(likelihood, rates, strict=True)) / sum(likelihood)
    return mean, likelihood


def endpoints(rows, mass):
    """Only the delivery channel depends on r. A frozen plan has affine net."""
    pairs = [(pair, t.transmit(pair, HALF)) for pair in rows]
    if sum(t.pool(pair)[0] for pair in rows) != mass:
        raise ArithmeticError("history mass")

    @cache
    def freeze(belief):
        clean = noisy = verified = 0
        for pair, randomized in pairs:
            plan = (
                t.policy(t.transmit(pair, belief))
                if belief is not None
                else (t.action(t.pool(pair)),)
            )
            _, _, v0, n0 = t.score(plan, pair)
            _, _, v1, n1 = t.score(plan, randomized)
            if v1 != 2 * v0:
                raise ArithmeticError("verification depends on unseen message")
            clean += n0
            noisy += n1
            verified += v0
        return Q(clean, 128 * mass), Q(noisy, 256 * mass), Q(verified, mass)

    return freeze


def realize(line, r):
    left, right, verified = line
    return {"net": (1 - 2 * r) * left + 2 * r * right, "verification": verified}


def evaluate(freeze, n, rates=t.RATES):
    prior = sum(rates) / len(rates)
    samples = []
    for m in range(n + 1):
        belief, weights = calibration(n, m, rates)
        policy = freeze(belief)
        net = realize(policy, belief)["net"]
        for alternative in (prior, Q(0), None):
            if net < realize(freeze(alternative), belief)["net"]:
                raise ArithmeticError("posterior decision")
        samples.append((policy, weights))
    rows = []
    for i, r in enumerate(rates):
        probabilities = [w[i] for _, w in samples]
        if sum(probabilities) != 1:
            raise ArithmeticError("binomial normalization")
        forecasts = [realize(line, r) for line, _ in samples]
        posterior = {
            field: sum(
                p * x[field] for p, x in zip(probabilities, forecasts, strict=True)
            )
            for field in FIELDS
        }
        known = realize(freeze(r), r)
        if any(x["net"] > known["net"] for x in forecasts):
            raise ArithmeticError("perfect information")
        delta = posterior["net"] - realize(freeze(prior), r)["net"]
        rows.append(
            {
                "r": r,
                "posterior": posterior,
                "known": known,
                "naive": realize(freeze(Q(0)), r),
                "skip": realize(freeze(None), r),
                "gain": delta,
                "per_pair": delta / n if n else None,
            }
        )
    avg = {
        m: {k: sum(x[m][k] for x in rows) / len(rows) for k in FIELDS} for m in METHODS
    }
    gain = sum(row["gain"] for row in rows) / len(rows)
    return {
        "pairs": n,
        "average": avg,
        "gain": gain,
        "per_pair": gain / n if n else None,
        "by_rate": rows,
    }


def study():
    bins, joint, _, scale = t.inputs()
    histories = t.data(bins, joint)
    freeze = endpoints(histories, len(bins) * scale ** (t.N + 2))
    results = [evaluate(freeze, n) for n in SIZES]
    if freeze(HALF) != freeze(None):
        raise ArithmeticError("uninformative sign")
    gains = [v["gain"] for v in results]
    if gains[0] or gains != sorted(gains):
        raise ArithmeticError("calibration value")
    return {
        "study": "WAYPOINT",
        "kind": "F",
        "histograms": len(histories),
        "n": t.N,
        "rates": t.RATES,
        "cost": t.COST,
        "scope": "The true rate is uniform and shared only through the delivery channel. The decision sees the disagreement count, never the rate except in known.",
        "units": "Net includes verification and natural probe costs, excluding calibration. Gain is the signed break-even total calibration price for one forecast relative to zero pairs. Per_pair divides this by pair count. Negative conditional values mean a loss before any fee.",
        "rows": results,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
