"""PLUMB. Exact h-estimation risks for eight checks under uncertain sensor error."""

import json
from fractions import Fraction as F
from itertools import product
from math import prod

HALF = F(1, 2)
ERRORS = (F(1, 8), F(1, 4), F(3, 8))
HAZARDS = tuple(F(i, 4) for i in range(5))
WORLDS = tuple(product(ERRORS, HAZARDS))
PRIORS = (F(1, 5), HALF, F(4, 5))
THRESHOLDS = (None, F(1, 16), F(1, 8), F(1, 4))


def histories(a, h, tools, checks_per_tool):
    """Mass of each ordered bit string, lexicographically, conditional on (a, h)."""
    # For one tool, mix over a single shared H after multiplying sensor terms.
    block = []
    for bits in product((0, 1), repeat=checks_per_tool):
        block.append(
            (1 - h) * prod(a if bit else 1 - a for bit in bits)
            + h * prod(1 - a if bit else a for bit in bits)
        )
    # New tools redraw H. The context retains both a and h across tools.
    probabilities = tuple(prod(parts) for parts in product(block, repeat=tools))
    if sum(probabilities) != 1:
        raise ArithmeticError("unnormalized history distribution")
    return probabilities


def prior(half_mass):
    return tuple(
        (half_mass if h == HALF else (1 - half_mass) / 4) / len(ERRORS)
        for _, h in WORLDS
    )


def posterior_means(likelihoods, half_mass):
    weights = prior(half_mass)
    for column in zip(*likelihoods, strict=True):
        joint = [w * p for w, p in zip(weights, column, strict=True)]
        yield sum(p * h for p, (_, h) in zip(joint, WORLDS, strict=True)) / sum(joint)


def decide(mean, threshold):
    if threshold is not None and abs(mean - HALF) <= threshold:
        return HALF
    return mean


def risk(probabilities, estimates, h):
    return sum(
        p * (estimate - h) ** 2
        for p, estimate in zip(probabilities, estimates, strict=True)
    )


def mean(values):
    return sum(values) / len(values)


def half_mean(values):
    return mean([v for v, (_, h) in zip(values, WORLDS, strict=True) if h == HALF])


def descending(values):
    """Zero-based world indices. Stable sorting preserves world order on ties."""
    return sorted(range(len(values)), key=values.__getitem__, reverse=True)


def compare(risks, reference):
    delta = [r - b for r, b in zip(risks, reference, strict=True)]
    order = descending(delta)
    return {
        "delta_mse": mean(delta),
        "delta_half_mse": half_mean(delta),
        "both_lower": mean(delta) < 0 and half_mean(delta) < 0,
        "delta_risks": delta,
        "delta_order_desc": order,
        "worse": [i for i in order if delta[i] > 0],
    }


def evaluate(tools, checks_per_tool):
    likelihoods = [histories(a, h, tools, checks_per_tool) for a, h in WORLDS]
    predictive = [mean(column) for column in zip(*likelihoods, strict=True)]
    uniform = tuple(posterior_means(likelihoods, F(1, 5)))

    def risks_for(estimates):
        return [
            risk(probabilities, estimates, h)
            for probabilities, (_, h) in zip(likelihoods, WORLDS, strict=True)
        ]

    baseline = risks_for(uniform)
    for mass in PRIORS:
        raw = tuple(posterior_means(likelihoods, mass))
        raw_risks = risks_for(raw)
        for threshold in THRESHOLDS:
            estimates = tuple(decide(m, threshold) for m in raw)
            risks = risks_for(estimates)
            comparison = compare(risks, baseline)
            # Under squared loss the exact excess Bayes risk is the expected
            # squared difference from the true posterior mean.
            excess = sum(
                p * (x - y) ** 2
                for p, x, y in zip(predictive, estimates, uniform, strict=True)
            )
            if comparison["delta_mse"] != excess:
                raise ArithmeticError("posterior risk decomposition failed")
            yield {
                "tools": tools,
                "checks_per_tool": checks_per_tool,
                "prior_half": mass,
                "threshold": threshold,
                "mse": mean(risks),
                "half_mse": half_mean(risks),
                "risks": risks,
                "risk_order_desc": descending(risks),
                "vs_uniform_raw": comparison,
                "vs_same_prior_raw": compare(risks, raw_risks),
            }


def study():
    return {
        "study": "PLUMB",
        "target": "h",
        "truth": "uniform over worlds",
        "worlds": [{"a": a, "h": h} for a, h in WORLDS],
        "indices": "zero-based into worlds, ties by ascending index",
        "delta": "candidate minus reference within design",
        "rows": [row for design in ((8, 1), (4, 2)) for row in evaluate(*design)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, indent=2))
