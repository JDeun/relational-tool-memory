"""TROGON. Confidence in repeated ordinary probes with persistent failures."""

import json
from decimal import Decimal
from fractions import Fraction as Q
from itertools import product
from math import comb

CAUSES = (1, -1, 0)  # Also the MAP tie order.
PRIOR = {1: Q(1, 2), -1: Q(1, 4), 0: Q(1, 4)}
SIGNS = {1: Q(3, 4), -1: Q(1, 4)}
LINK = {1: Q(3, 4), 0: Q(1, 4)}
RHO = Q(9, 16)
CUTOFF = Q(4, 5)
MODELS = ("shared", "redrawn", "naive")
SIZES = (0, 1, 2, 4, 8, 16, 32)


def nuisance():
    """Distribution of K G L shared by all observations of one device."""
    weights = dict.fromkeys(CAUSES, Q(0))
    for k, g, link in product(SIGNS, SIGNS, LINK):
        weights[k * g * link] += SIGNS[k] * SIGNS[g] * LINK[link]
    assert sum(weights.values()) == 1
    return weights


FAILURES = nuisance()
MEAN = sum(t * p for t, p in FAILURES.items())


def count_law(n, plus, mu):
    p = (1 + RHO * mu) / 2
    return comb(n, plus) * p**plus * (1 - p) ** (n - plus)


def joint(n, plus, model):
    """Mass of the cause and the number of positive signs under each assumption."""
    if model == "shared":
        return {
            c: PRIOR[c]
            * sum(prob * count_law(n, plus, c * t) for t, prob in FAILURES.items())
            for c in CAUSES
        }
    factor = {"redrawn": MEAN, "naive": 1}[model]
    return {c: PRIOR[c] * count_law(n, plus, c * factor) for c in CAUSES}


def normalize(masses):
    total = sum(masses.values())
    return {c: masses[c] / total for c in CAUSES}


def at_limit(mu, model):
    """Infinite data identify mu, which need not be C."""
    if model == "shared":
        return normalize(limit_mass(mu))
    # In both misspecified models an extreme true rate is at or beyond
    # the corresponding endpoint. The Bernoulli KL minimizer is unique.
    assert model in ("redrawn", "naive") and 0 < MEAN < 1
    return {c: Q(c == mu) for c in CAUSES}


def limit_mass(mu):
    return {
        c: PRIOR[c] * sum(p for t, p in FAILURES.items() if c * t == mu) for c in CAUSES
    }


def score(events):
    """Integrate predictions under the real law, including abstained events."""
    total = hits = brier = answered = false_confident = Q(0)
    for truth, forecast in events:
        mass = sum(truth.values())
        assert sum(forecast.values()) == 1
        decision = max(CAUSES, key=forecast.get)
        total += mass
        hits += truth[decision]
        # Sum of three squared errors against a one-hot target.
        brier += mass * (1 + sum(p * p for p in forecast.values())) - 2 * sum(
            truth[c] * forecast[c] for c in CAUSES
        )
        if forecast[decision] >= CUTOFF:
            answered += mass
            false_confident += mass - truth[decision]
    assert total == 1 and 0 <= false_confident <= answered <= 1
    return {
        "accuracy": hits,
        "brier": brier,
        "answered": answered,
        "error_given_answer": false_confident / answered if answered else None,
        "false_confident": false_confident,
    }


def compare(n):
    if n is None:
        rows = {
            m: score((limit_mass(mu), at_limit(mu, m)) for mu in CAUSES) for m in MODELS
        }
    else:
        actual = [joint(n, k, "shared") for k in range(n + 1)]
        rows = {
            m: score(
                (truth, normalize(joint(n, k, m))) for k, truth in enumerate(actual)
            )
            for m in MODELS
        }
    assert all(rows["shared"]["accuracy"] >= row["accuracy"] for row in rows.values())
    assert all(rows["shared"]["brier"] <= row["brier"] for row in rows.values())
    return rows


def study():
    return {
        "rows": {n: compare(n) for n in SIZES},
        "limit": compare(None),
        "posterior_by_mu": {m: {mu: at_limit(mu, m) for mu in CAUSES} for m in MODELS},
        "cutoff": CUTOFF,
    }


def exact(value):
    # The sum of squared posterior errors can have >4300 decimal digits.
    # Decimal(integer) is exact regardless of the decimal arithmetic context.
    if not isinstance(value, Q):
        raise TypeError(type(value).__name__)
    if value.denominator == 1:
        return str(Decimal(value.numerator))
    return f"{Decimal(value.numerator)}/{Decimal(value.denominator)}"


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=exact, separators=(",", ":")))
