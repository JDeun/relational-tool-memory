"""IRON. Enumerate complete control trees separately for every observed cue."""

import json
from fractions import Fraction as Q
from itertools import product
from math import lcm, prod

GAINS = (Q(-1, 4), Q(0), Q(1, 16), Q(1, 4), Q(3, 4))
LOSSES = (Q(1, 8), Q(3, 4))
PRICES = (Q(1, 1024), Q(1, 128), Q(1, 32))
BITS = (0, 1)
CUES = tuple(product(BITS, repeat=3))
COST = {"R": 1, "F": 3}
DEPTH = 3
# Eight equally likely (need, world, copy) states, three cue noises and
# three control noises. Short and deterministic paths use this same scale.
TOTAL = 8 * (8 * 4 * 32) * 8**DEPTH


def trees(depth, path=()):
    """A policy is its tuple of stopping paths, in stop, R, F tie order."""
    yield (path,)
    if depth:
        for action in COST:
            branches = [trees(depth - 1, path + ((action, bit),)) for bit in BITS]
            for zero, one in product(*branches):
                yield zero + one


def controls(path, world, copy):
    """Numerator of the observed response sequence on scale 8**DEPTH."""
    weight = 8 ** (DEPTH - len(path))
    saved = None
    for action, bit in path:
        if action == "R" and copy and saved is not None:
            if bit != saved:
                return 0
            weight *= 8
        else:
            weight *= 7 if bit != world else 1
            if copy and action == "R":
                saved = bit
    return weight


def masses(cue, path):
    """Joint mass of (cue, terminal path, N) for N=0 and N=1."""
    out = [0, 0]
    for need, world in product(BITS, repeat=2):
        s = need ^ world
        num = prod(
            d - 1 if bit == expected else 1
            for bit, expected, d in zip(cue, (s, s, 1 - s), (8, 4, 32), strict=True)
        )
        out[need] += num * sum(controls(path, world, copy) for copy in BITS)
    return tuple(out)


def compile_panel(cue, plans):
    paths = sorted({p for plan in plans for p in plan})
    index = {p: i for i, p in enumerate(paths)}
    rows = [masses(cue, p) for p in paths]
    fees = [
        sum(pair) * sum(COST[action] for action, _ in p)
        for p, pair in zip(paths, rows, strict=True)
    ]
    root = rows[index[()]]
    catalog = []
    for plan in plans:
        ids = tuple(index[p] for p in plan)
        if any(sum(rows[i][n] for i in ids) != root[n] for n in BITS):
            raise ArithmeticError("incomplete partition")
        catalog.append((ids, sum(fees[i] for i in ids)))
    return rows, catalog, sum(root)


def best(panel, g, h, c):
    rows, catalog, _ = panel
    scale = lcm(g.denominator, h.denominator, c.denominator)
    gain, loss, fee = (int(v * scale) for v in (g, h, c))
    # At each leaf N is hidden. Choose the opposite answer only when the
    # combined mass-weighted gain is strictly positive.
    values = [max(0, gain * one - loss * zero) for zero, one in rows]
    net = [sum(values[i] for i in ids) - units * fee for ids, units in catalog]
    top = max(net)
    return {
        "index": net.index(top),
        "ties": net.count(top),
        "net": Q(top, TOTAL * scale),
    }


def study():
    plans = tuple(trees(DEPTH))
    if len(plans) != 723 or len(set(plans)) != len(plans):
        raise ArithmeticError("tree count")
    panels = [compile_panel(cue, plans) for cue in CUES]
    if sum(panel[2] for panel in panels) != TOTAL:
        raise ArithmeticError("cue mass")
    out = []
    for g, h, c in product(GAINS, LOSSES, PRICES):
        # Contributions already include the cue probability, in binary order.
        picks = [best(panel, g, h, c) for panel in panels]
        out.append(
            {
                "g": g,
                "h": h,
                "c": c,
                "net": sum(p["net"] for p in picks),
                "plans_per_cue": len(plans),
                "cues": picks,
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, allow_nan=False))
