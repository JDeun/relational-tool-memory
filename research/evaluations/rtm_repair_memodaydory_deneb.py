"""DENEB. Price a controlled pair of checks before predicting a separate tool."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm, prod

import rtm_repair_memodaydory_davis as d

DESIGNS = ("natural", "edge", "center")
KINDS = ("F", "joint")


def forced(noise, sigma, p):
    """A fresh polarity is drawn once, not separately for each event.

    At fixed p the order and actual values of F carry no information about
    the environment given the error count. Keep the six common bins anyway.
    """
    if p not in (Q(1, 8), Q(1, 2)):
        raise ValueError("unknown intervention")
    flip = Q(1, 2) + Q(sigma * (1 if p == Q(1, 8) else -2), 4)
    same = p**2 + (1 - p) ** 2
    low = (1 - flip) * (1 - noise) ** 2 + flip * noise**2
    high = (1 - flip) * noise**2 + flip * (1 - noise) ** 2
    return tuple(
        a * b for a in (1 - same, same) for b in (low, 2 * noise * (1 - noise), high)
    )


def experiments(noise, edge, sigma):
    natural = d.histogram(d.ep.law(noise, edge, sigma))
    outer = forced(noise, sigma, Q(1, 8))
    center = forced(noise, sigma, Q(1, 2))
    # The opposite edge has the same polarity law and F-agreement rate.
    recovered = tuple(
        edge * x + (1 - edge) * y for x, y in zip(outer, center, strict=True)
    )
    if natural != recovered or any(sum(row) != 1 for row in (outer, center)):
        raise ArithmeticError("invalid observation kernel")
    return natural, outer, center


def forms(kind):
    """Retain the first policy for each distinct linear net value."""
    basis = [tuple(int(i == j) for j in range(5)) for i in range(5)]
    return tuple(
        dict.fromkeys(
            tuple(d.scores(kind, name, x)[-1] for x in basis) for name in d.labels(kind)
        )
    )


def value(coeff, moments):
    n, a, g, b, c = moments
    return max(u * n + v * a + w * g + x * b + y * c for u, v, w, x, y in coeff)


def branch(weights, law, moments):
    return d.mix([p * w for p, w in zip(law, weights, strict=True)], moments)


def choose(values):
    return values.index(max(values))


def aggregate(rows, mass, unit):
    """Rows are (histogram mass, no-pair payoff, three pair payoffs)."""
    totals = [0] * len(DESIGNS)
    selected = [0] * len(DESIGNS)
    unique = [0] * len(DESIGNS)
    baseline = adaptive = tied = profitable = 0
    max_gain = Q(0)
    for weight, start, options in rows:
        if weight <= 0 or min(options) < start:
            raise ArithmeticError("observation can always be ignored")
        baseline += start
        for i, v in enumerate(options):
            totals[i] += v
        idx = choose(options)
        best = options[idx]
        adaptive += best
        selected[idx] += weight
        if options.count(best) == 1:
            unique[idx] += weight
        else:
            tied += weight
        if best > start:
            profitable += weight
        max_gain = max(max_gain, Q(best - start, weight * unit))
    if sum(selected) != mass or sum(unique) + tied != mass:
        raise ArithmeticError("incorrect history weights")
    denom = mass * unit
    fixed = choose(totals)

    def shares(values, normalizer):
        return {k: Q(v, normalizer) for k, v in zip(DESIGNS, values, strict=True)}

    return {
        "without_pair": Q(baseline, denom),
        "fixed": shares(totals, denom),
        "best_fixed": DESIGNS[fixed],
        "adaptive": Q(adaptive, denom),
        "adaptive_minus_best": Q(adaptive - totals[fixed], denom),
        "best_fixed_minus_without": Q(totals[fixed] - baseline, denom),
        "pair_break_even": Q(adaptive - baseline, denom),
        "largest_conditional_break_even": max_gain,
        "positive_gain_mass": Q(profitable, mass),
        "choice": shares(selected, mass),
        "strict_choice": shares(unique, mass),
        "tie": Q(tied, mass),
    }


def study():
    laws = [experiments(*args) for args in product(d.NOISE, d.EDGE, (-1, 0, 1))]
    scale = lcm(*(x.denominator for designs in laws for row in designs for x in row))
    blocks = [
        tuple(tuple(int(x * scale) for x in row) for row in designs) for designs in laws
    ]
    natural = [v[0] for v in blocks]
    # These moments always describe the final *natural* tool. Each design
    # affects only the evidence used to reweight the 45 hypotheses.
    moments = [d.mix(row, d.ROWS) for row in natural]
    kernels = [tuple(zip(*block, strict=True)) for block in zip(*blocks, strict=True)]
    coeff = {k: forms(k) for k in KINDS}
    rows = {k: [] for k in KINDS}
    n = 8
    for sample, _, mult in d.histories(n):
        weights = [mult * prod(row[i] for i in sample) for row in natural]
        prior = tuple(x * scale for x in d.mix(weights, moments))
        post = [[branch(weights, law, moments) for law in kernel] for kernel in kernels]
        for paths in post:
            if tuple(map(sum, zip(*paths, strict=True))) != prior:
                raise ArithmeticError("posterior does not integrate to prior")
        for k, linear in coeff.items():
            start = value(linear, prior)
            options = [sum(value(linear, x) for x in paths) for paths in post]
            rows[k].append((sum(weights), start, options))
    if len(rows["F"]) != comb(n + 5, 5):
        raise ArithmeticError("missing histories")
    return {
        "study": "DENEB",
        "histograms": len(rows["F"]),
        "hypotheses": len(laws),
        "n": n,
        "design_tie_order": DESIGNS,
        "units": "Final net includes the one-check policy cost. Pair break-even is the maximum common surcharge per mandatory verification pair relative to no pair. The largest conditional threshold allows skipping the pair.",
        "rows": [
            {"kind": k, **aggregate(rows[k], len(laws) * scale**n, 128 * scale**2)}
            for k in KINDS
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
