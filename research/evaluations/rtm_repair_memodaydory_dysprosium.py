"""DYSPROSIUM. Identify drift in the presence of common sign noise.

Let u=4 E[P]=ga, v=9 E[C]/4=gb and z=4 E[N]=gab. On the given
three-point grids for a,b, any nonzero u or v identifies a,b and g from
u,v alone even for continuous g in [0,1]: its magnitude gives 3g/4.
At u=v=0, g=0 could hide any pair. Pairing P,C adds t=9 E[PC]=ab.
At g=0 this distinguishes the product but not the individual pair.

If a,b can also vary continuously, u,v alone have a scale ambiguity
(e.g. (a,b,g)=(1/2,1/2,1/2) or (1/4,1/4,1)). For g>0 and ab nonzero,
adding independent N gives a=z/v, b=z/u, g=uv/z. Pairing P,C instead
gives g=sqrt(uv/t), then a=u/g and b=v/g. With exactly one nonzero
coordinate neither z nor t resolves the scale in general. If negative
g is allowed, (a,b,g) and (-a,-b,-g) share the P,C law, even paired;
N breaks that symmetry if gab is nonzero. The same-block reference
removes both forms of ambiguity: a=6 E[PR], b=27 E[CR]/8, g=3 E[R]/2,
including g=0. An independent reference does not recover PR and CR.
These claims concern exact distributions, not finite sample recovery.
"""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import prod

SIGNS = (-1, 1)
DRIFTS = (F(-3, 4), F(0), F(3, 4))
NOISE = (F(0), F(1, 2), F(1))
WORLDS = tuple(product(DRIFTS, DRIFTS, NOISE))
# A separate string denotes an independent block with a new common sign.
DESIGNS = {
    "N": ("N",),
    "P": ("P",),
    "C": ("C",),
    "NP": ("N", "P"),
    "NC": ("N", "C"),
    "PC": ("P", "C"),
    "NPC": ("N", "P", "C"),
    "paired_PC": ("PC",),
    "paired_NPC": ("N", "PC"),
    "separate_R": ("PC", "R"),
    "paired_PCR": ("PCR",),
    "paired_NPCR": ("N", "PCR"),
}


def probability(sign, mean):
    return (1 + sign * F(mean)) / 2


def block(labels, a, b, g):
    """Mix independent noisy reports over a single hidden sign G."""
    if labels not in ("N", "P", "C", "R", "PC", "PCR"):
        raise ValueError("N must be measured separately")
    raw = {"N": F(a * b, 4), "P": F(a, 4), "C": F(4 * b, 9), "R": F(2, 3)}
    return {
        obs: sum(
            probability(s, g)
            * prod(
                probability(s * val, raw[label])
                for label, val in zip(labels, obs, strict=True)
            )
            for s in SIGNS
        )
        for obs in product(SIGNS, repeat=len(labels))
    }


def law(design, world):
    """Full observable distribution in lexicographic sign order."""
    components = [block(labels, *world) for labels in design]
    return {
        tuple(value for signs in observation for value in signs): prod(
            distribution[signs]
            for distribution, signs in zip(components, observation, strict=True)
        )
        for observation in product(*components)
    }


def moment(distribution, indices):
    return sum(
        mass * prod(signs[i] for i in indices) for signs, mass in distribution.items()
    )


def validate(design, world, distribution):
    """Check all nonempty sign moments, which determine the full law."""
    a, b, g = world
    means = {
        "": F(1),
        "N": g * a * b / 4,
        "P": g * a / 4,
        "C": 4 * g * b / 9,
        "R": 2 * g / 3,
        "PC": a * b / 9,
        "PR": a / 6,
        "CR": 8 * b / 27,
        "PCR": 2 * g * a * b / 27,
    }
    labels = "".join(design)
    assert len(distribution) == 2 ** len(labels)
    assert sum(distribution.values()) == 1 and min(distribution.values()) >= 0
    for size in range(1, len(labels) + 1):
        for indices in combinations(range(len(labels)), size):
            chosen = {labels[i] for i in indices}
            expected = prod(
                means["".join(v for v in group if v in chosen)] for group in design
            )
            assert moment(distribution, indices) == expected


def audit(design):
    groups = defaultdict(list)
    for world in WORLDS:
        distribution = law(design, world)
        validate(design, world, distribution)
        groups[tuple(distribution.values())].append(world)

    # Each possible alternative may have any g, even in the per-g summaries.
    candidates = {world: group for group in groups.values() for world in group}

    def counts(worlds):
        return {
            name: sum(
                len({tuple(w[i] for i in idx) for w in candidates[world]}) == 1
                for world in worlds
            )
            for name, idx in {
                "a": (0,),
                "b": (1,),
                "ab_pair": (0, 1),
                "g": (2,),
                "all": (0, 1, 2),
            }.items()
        }

    return {
        "classes": len(groups),
        "identified": counts(WORLDS),
        "by_g": {
            str(g): counts([world for world in WORLDS if world[2] == g]) for g in NOISE
        },
        "ambiguous_pair": [
            group for group in groups.values() if len({w[:2] for w in group}) > 1
        ],
    }


def run():
    return {
        "worlds": len(WORLDS),
        "per_g": len(DRIFTS) ** 2,
        "designs": {name: audit(design) for name, design in DESIGNS.items()},
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True))
