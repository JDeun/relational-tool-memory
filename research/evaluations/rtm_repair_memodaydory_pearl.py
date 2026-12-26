"""PEARL. Amortize one pre-prediction verification pair across fresh tools."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm, prod

import rtm_repair_memodaydory_deneb as den
from rtm_repair_memodaydory_deneb import DESIGNS, d

USES = (1, 2, 4, 8, 16, 32)
PAIR_COST = Q(2, 128)


def integer_rows(kind, worlds, scale, n):
    """Integrate utilities of final policies before optimizing the pair design.

    Each natural target tool can condition on its own probe and the shared
    evidence only. Denote the best single-target utility given the evidence
    by V. Conditional linearity gives r*V for r requests, even though
    integrating out the common world makes their successes dependent.
    """
    # world[0] is the natural six-bin law. The final tool is always natural.
    labels = d.labels(kind)
    payoffs = [
        tuple(d.scores(kind, name, d.mix(world[0], d.ROWS))[-1] for name in labels)
        for world in worlds
    ]
    # Retain policies with distinct payoffs, in tie order.
    policies = tuple(dict.fromkeys(zip(*payoffs, strict=True)))
    rewards = tuple(zip(*policies, strict=True))
    kernels = [tuple(zip(*block, strict=True)) for block in zip(*worlds, strict=True)]
    for sample, _, mult in d.histories(n):
        weights = [mult * prod(world[0][i] for i in sample) for world in worlds]
        start = max(d.mix(weights, rewards)) * scale
        designs = []
        for kernel in kernels:
            branches = [
                d.mix([w * p for w, p in zip(weights, law, strict=True)], rewards)
                for law in kernel
            ]
            # One policy for all branches must recover the no-pair value.
            if max(map(sum, zip(*branches, strict=True))) != start:
                raise ArithmeticError("invalid branch integration")
            designs.append(sum(map(max, branches)))
        yield sum(weights), start, designs


def crossover(delta):
    """Smallest integer number of uses with strictly positive expected gain."""
    return None if delta <= 0 else int(PAIR_COST // delta) + 1


def budget(rows, mass, unit, uses):
    """All values are integer sums until the final normalization."""
    if uses <= 0 or unit % 64:
        raise ValueError("invalid units")
    scale = mass * unit * uses
    gross = [0] * 3
    gated = [0] * 3
    bought = [0] * 3
    selected = [0] * 3
    skipped = tied = free = adaptive = 0
    for weight, start, options in rows:
        if weight <= 0 or len(options) != 3 or min(options) < start:
            raise ArithmeticError("invalid history")
        skip = uses * start
        free += skip
        net = [uses * v - weight * (unit // 64) for v in options]
        for i, value in enumerate(net):
            gross[i] += value
            gated[i] += max(skip, value)
            if value > skip:
                bought[i] += weight
        best = den.choose(net)
        if net[best] > skip:
            adaptive += net[best]
            selected[best] += weight
        else:
            skipped += weight
            if net[best] == skip:
                tied += weight
            adaptive += skip
    if sum(selected) + skipped != mass or adaptive < max(gated) or min(gated) < free:
        raise ArithmeticError("mispriced decision")

    def entry(total, paid):
        return {
            "net": Q(total, scale),
            "buy": Q(paid, mass),
            "gain": Q(total - free, scale),
        }

    always = {k: entry(gross[i], mass) for i, k in enumerate(DESIGNS)}
    optional = {k: entry(gated[i], bought[i]) for i, k in enumerate(DESIGNS)}
    return {
        "uses": uses,
        "without_pair": entry(free, 0),
        "mandatory": always,
        "best_mandatory": DESIGNS[den.choose(gross)],
        "gate_only": optional,
        "best_gate_only": DESIGNS[den.choose(gated)],
        "adaptive": entry(adaptive, mass - skipped),
        "adaptive_design_mass": {
            k: Q(selected[i], mass) for i, k in enumerate(DESIGNS)
        },
        "adaptive_tie_skip": Q(tied, mass),
        "gate_minus_mandatory": Q(max(gated) - max(gross), scale),
        "adaptive_minus_gate": Q(adaptive - max(gated), scale),
    }


def summarize(kind, rows, mass, unit):
    if sum(w for w, _, _ in rows) != mass:
        raise ArithmeticError("incorrect mass")
    gains = [Q(sum(v[i] - a for _, a, v in rows), mass * unit) for i in range(3)]
    earliest = max(Q(max(v) - a, w * unit) for w, a, v in rows)
    curve = [budget(rows, mass, unit, r) for r in USES]
    first = crossover(max(gains))
    for item in curve:
        uses = item["uses"]
        for i, name in enumerate(DESIGNS):
            if item["mandatory"][name]["gain"] != gains[i] - PAIR_COST / uses:
                raise ArithmeticError("fixed cost discrepancy")
        if (item["adaptive"]["buy"] > 0) != (uses * earliest > PAIR_COST):
            raise ArithmeticError("incorrect gate threshold")
    return {
        "kind": kind,
        "mandatory_first_profitable": first,
        "first_positive_purchase_mass": crossover(earliest),
        "design_first_profitable": dict(
            zip(DESIGNS, map(crossover, gains), strict=True)
        ),
        "gross_gain_per_use": dict(zip(DESIGNS, gains, strict=True)),
        "rows": curve,
    }


def study():
    n = 8
    laws = [den.experiments(*args) for args in product(d.NOISE, d.EDGE, (-1, 0, 1))]
    scale = lcm(*(x.denominator for world in laws for row in world for x in row))
    worlds = [
        tuple(tuple(int(x * scale) for x in row) for row in world) for world in laws
    ]
    mass = len(worlds) * scale**n
    unit = 128 * scale**2
    out = []
    for kind in den.KINDS:
        rows = list(integer_rows(kind, worlds, scale, n))
        if len(rows) != comb(n + 5, 5):
            raise ArithmeticError("missing histories")
        out.append(summarize(kind, rows, mass, unit))
    return {
        "study": "PEARL",
        "n": n,
        "histograms": comb(n + 5, 5),
        "worlds": len(worlds),
        "pair_cost": PAIR_COST,
        "tie_order": ["skip", *DESIGNS],
        "units": "Net per request includes final probe and allocated pair cost. Buy is the probability of one purchase per shared history. Thresholds are integer use counts, null for no finite threshold.",
        "kinds": out,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
