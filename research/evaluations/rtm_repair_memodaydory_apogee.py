"""APOGEE. Minimum summary states for exact actions under indexed bit flips."""

import json
from bisect import bisect_right

import rtm_repair_memodaydory_nadir as n
import rtm_repair_memodaydory_zenith as z


def changes(lines):
    """Find cuts for one history/report pair, including isolated tie winners.

    (x, 0) takes effect at x, (x, 1) strictly after x. The plan index is
    decisive, including both branches of an audit. Never collapse plans by
    their payoff vectors. ZENITH puts the no-cost alternatives first.
    """
    points = z.bounds(lines)
    winners = set()
    previous = None
    cuts = []
    for i, x in enumerate(points):
        probes = [x]
        if i + 1 < len(points):
            probes.append((x + points[i + 1]) / 2)
        for side, q in enumerate(probes):
            u = q.numerator
            d = q.denominator - u
            plan = max(
                range(len(lines)), key=lambda j: u * lines[j][3] + d * lines[j][7]
            )
            if lines[plan] != z.choose(lines, q):
                raise ArithmeticError("policy value disagreement")
            if plan == previous:
                continue
            # Each plan wins an intersection of strict and weak affine
            # half-spaces, hence can occupy only one contiguous interval.
            if plan in winners:
                raise ArithmeticError("noncontiguous plan")
            winners.add(plan)
            if previous is not None:
                cuts.append((x, side))
            previous = plan
    return cuts


def compile_cuts():
    # A single changed coordinate changes the whole vector of decisions.
    # No coordinate can return to its previous plan, so neither can the
    # vector. Its exact identifier is the number of union cuts passed.
    bins, joint, _, _ = z.t.inputs()
    cuts = set()
    pairs = 0
    for pair in z.t.data(bins, joint):
        for reports in z.p.LIKELIHOOD:
            lines = z.options(*z.p.branches(pair, reports))
            if len(lines) != 10:
                raise ArithmeticError("unexpected action space")
            cuts.update(changes(lines))
            pairs += 1
    if pairs != 5148:
        raise ArithmeticError("incomplete history/report enumeration")
    return sorted(cuts), pairs


def policy_id(cuts, q):
    return bisect_right(cuts, (q, 0))


def beliefs(h, steps):
    """Integer word index with the earliest calibration in the high bit."""
    states = [(1, 1)]
    for _ in range(steps):
        after = []
        for pair in states:
            for bit in (0, 1):
                (u, d), (v, e) = n.branches(pair, h, bit)
                after.append((u + v, d + e))
        states = after
    if sum(map(sum, states)) != 2 * n.SCALE**steps:
        raise ArithmeticError("calibration mass")
    return [n.posterior(pair) for pair in states]


def partition(values):
    ids = {}
    return [ids.setdefault(v, len(ids)) for v in values], len(ids)


def minimum(labels):
    """Minimize a Moore machine whose inputs are flip indices, never old bits.

    Depth k distinguishes words iff some edit sequence of length <= k
    produces different outputs. A fixed point supplies a closed transition
    table, sufficient for arbitrary edits including undo and reapplication.
    """
    size = len(labels)
    if not size or size & (size - 1):
        raise ValueError("one label per binary word required")
    masks = [1 << j for j in range(size.bit_length() - 1)]
    colors, initial = partition(labels)
    counts = [initial]
    while True:
        refined, count = partition(
            (c, *(colors[w ^ m] for m in masks)) for w, c in enumerate(colors)
        )
        counts.append(count)
        if refined == colors:
            break
        colors = refined
    # Independent certificate. Flips act by XOR translations. Words 0 and
    # delta are equivalent iff delta preserves every translated output.
    for delta, c in enumerate(colors):
        period = all(labels[i] == labels[i ^ delta] for i in range(size))
        if period != (c == colors[0]):
            raise ArithmeticError("translation certificate")
    if colors.count(colors[0]) * count != size:
        raise ArithmeticError("coset size")
    return {"now": initial, "one_flip": counts[1], "arbitrary": count}


def row(h, steps, cuts):
    probs = beliefs(h, steps)
    cause = [q >= n.HALF for q in probs]
    policy = [policy_id(cuts, q) for q in probs]
    return {
        "h": h,
        "cause": minimum(cause),
        "F": minimum(policy),
        "both": minimum(list(zip(cause, policy, strict=True))),
        "posterior": minimum(probs),
    }


def study():
    cuts, pairs = compile_cuts()
    return {
        "study": "APOGEE",
        "steps": n.STEPS,
        "words": 1 << n.STEPS,
        "calibration_cost": n.COST * n.STEPS,
        "history_report_pairs": pairs,
        "policy_regions": len(cuts) + 1,
        "units": "Minimum state counts at known h. One flip includes the current output. Arbitrary includes every sequence of indexed flips. No external history.",
        "rows": [row(h, n.STEPS, cuts) for h in z.RATES],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
