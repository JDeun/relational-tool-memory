"""STONEFISH. Selection-aware inference from error flags and paid confirmations."""

import json
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import comb, prod

PRIORS = (Q(1, 8), Q(3, 8))
ACCURACY = Q(7, 8)
SIZES = (1, 4, 16, 64)
METHODS = ("signal", "joint", "independent", "selected_only")
CATEGORIES = ("S0", "S1_R0", "S1_R1")
DEN = 64
SCALE = 10**44


def observable(p):
    """Marginalize the hidden error before comparing the two environments."""
    signal = p * ACCURACY + (1 - p) * (1 - ACCURACY)
    both = p * ACCURACY**2 + (1 - p) * (1 - ACCURACY) ** 2
    return (1 - signal, signal - both, both)


def factors(p):
    """Relative likelihoods, dropping only factors common to both worlds.

    For selected_only, S=0 has likelihood factor 1: even the number of
    paid checks is treated as externally fixed, not as evidence about H.
    """
    joint = observable(p)
    miss, flag = joint[0], 1 - joint[0]
    rows = {
        "signal": (miss, flag, flag),
        "joint": joint,
        "independent": (miss, flag * miss, flag * flag),
        "selected_only": (Q(1), miss, flag),
    }
    result = {}
    for name, row in rows.items():
        scale = DEN if name == "joint" else DEN**2
        weights = tuple(v * scale for v in row)
        if any(w.denominator != 1 or w <= 0 for w in weights):
            raise ArithmeticError("invalid likelihood units")
        result[name] = tuple(map(int, weights))
    return result


TABLE = tuple(factors(p) for p in PRIORS)


def histograms(n):
    for paid in range(n + 1):
        for positive in range(paid + 1):
            yield (
                (n - paid, paid - positive, positive),
                comb(n, paid) * comb(paid, positive),
            )


def likelihood(weights, counts):
    return prod(v**k for v, k in zip(weights, counts, strict=True))


def posterior_weights(name, counts):
    return tuple(likelihood(row[name], counts) for row in TABLE)


def decimal(numerator, denominator):
    with localcontext() as ctx:
        ctx.prec = 40
        return format(Decimal(numerator) / Decimal(denominator), ".24f")


class Scores:
    def __init__(self):
        self.hits = [0, 0]
        self.ties = [0, 0]
        self.mean = [0, 0]
        self.brier = [0, 0]
        self.excess = [0, 0]

    def add(self, multiplicity, true, model):
        # A common denominator DEN**n normalizes the true histogram weights.
        # Compute decisions and each summand with integers. Round down only
        # after weighting, avoiding an enormous LCM of posterior denominators.
        num = model[1]
        den = sum(model)
        chosen = int(model[1] > model[0])
        err = num * sum(true) - true[1] * den
        for h in (0, 1):
            mass = multiplicity * true[h]
            self.hits[h] += mass * int(chosen == h)
            self.ties[h] += mass * int(model[1] == model[0])
            weighted = mass * SCALE
            self.mean[h] += weighted * num // den
            self.brier[h] += weighted * (num - h * den) ** 2 // den**2
            self.excess[h] += weighted * err**2 // (den * sum(true)) ** 2

    def report(self, total):
        scaled = total * SCALE
        return {
            "accuracy": decimal(sum(self.hits), 2 * total),
            "accuracy_exact": str(Q(sum(self.hits), 2 * total)),
            "ties_exact": str(Q(sum(self.ties), 2 * total)),
            "mse": decimal(sum(self.brier), 2 * scaled),
            "mse_against_joint": decimal(sum(self.excess), 2 * scaled),
            "by_H": {
                str(h): {
                    "accuracy": decimal(self.hits[h], total),
                    "posterior_H1": decimal(self.mean[h], scaled),
                    "bias": decimal(self.mean[h] - h * scaled, scaled),
                    "mse": decimal(self.brier[h], scaled),
                }
                for h in (0, 1)
            },
        }


def study(n):
    total = DEN**n
    tools = {name: Scores() for name in METHODS}
    mass = [0, 0]
    bins = 0
    for counts, mult in histograms(n):
        bins += 1
        true = posterior_weights("joint", counts)
        for h in (0, 1):
            mass[h] += mult * true[h]
        for name, row in tools.items():
            row.add(mult, true, posterior_weights(name, counts))
    if mass != [total, total] or bins != comb(n + 2, 2):
        raise ArithmeticError("incomplete count distribution")
    # Before formatting, each conditional aggregate is low by < bins integer
    # units out of SCALE*DEN**n. Validate the orthogonal Brier decomposition.
    joint = tools["joint"]
    if abs(sum(joint.mean) - total * SCALE) > 2 * bins:
        raise ArithmeticError("posterior not calibrated on average")
    for row in tools.values():
        if sum(row.hits) > sum(joint.hits):
            raise ArithmeticError("exceeded Bayes classification rate")
        residual = sum(row.brier) - sum(joint.brier) - sum(row.excess)
        if abs(residual) > 6 * bins:
            raise ArithmeticError("Brier decomposition failed")
    return {
        "histograms": bins,
        "methods": {k: v.report(total) for k, v in tools.items()},
    }


def limits():
    # Under true H=h, DEN times the per-record expected log likelihood ratio
    # has the sign of the log ratio evaluated on the exact population counts.
    # A nonzero drift determines the almost-sure posterior limit by the LLN.
    out = {}
    for h, p in enumerate(PRIORS):
        counts = TABLE[h]["joint"]
        selected = Q(counts[2], sum(counts[1:]))
        directions = {}
        for name in METHODS:
            a, b = posterior_weights(name, counts)
            if a == b:
                raise ArithmeticError("zero drift needs a separate argument")
            directions[name] = int(b > a)
        out[str(h)] = {
            "error_probability": str(p),
            "marginal_R1": str(Q(sum(counts[1:]), DEN)),
            "selected_R1": str(selected),
            "posterior_H1_limit": directions,
        }
    return out


def audit():
    return {
        "categories": CATEGORIES,
        "category_masses64": [r["joint"] for r in TABLE],
        "records": {str(n): study(n) for n in SIZES},
        "limits": limits(),
        "note": "Equal prior. Ties choose H=0. Bias is mean posterior minus H. MSE targets H, mse_against_joint targets the true posterior. Decimal fields have 24 places.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
