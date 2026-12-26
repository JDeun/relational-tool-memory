"""BINNACLE. Exact inference from four noisy observations of a tool and meter.

Each two-bit word packs its first bit high: RG for states, SC for history
and Y1 Y2 for the current display. Joint masses keep common integer scales
until a probability or expected loss is required.
"""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import pairwise, product
from math import prod

WORDS = range(4)
STEPS = 4
NOISE = (3, 1)  # denominator 4
STARTS = (2, 1)  # (R,G) = (1,0), (0,1)


def emission(state, obs):
    r, g = divmod(state, 2)
    s, c = divmod(obs, 2)
    return NOISE[s ^ r ^ g] * NOISE[c ^ g]


def transition(flip_r, flip_g):
    """Independent changes with probabilities flip_r/8 and flip_g/8."""

    def weight(delta):
        return (8 - flip_r, flip_r)[delta >> 1] * (8 - flip_g, flip_g)[delta & 1]

    return tuple(tuple(weight(i ^ j) for j in WORDS) for i in WORDS)


def query(state, y):
    """Joint (answer, Y=y) masses over fair AB and two fresh errors, /64."""
    r, g = divmod(state, 2)
    result = [0, 0]
    for ab in WORDS:
        errors = ab ^ (g << 1) ^ y
        answer = (0, 1, 1, r)[ab]
        result[answer] += NOISE[errors >> 1] * NOISE[errors & 1]
    return tuple(result)


def forward(history, kernel, prefix=()):
    """Unnormalized filtering trace, optionally reusing an unchanged prefix."""
    trace = list(prefix)
    for obs in history[len(trace) :]:
        prior = (
            [sum(trace[-1][i] * kernel[i][j] for i in WORDS) for j in WORDS]
            if trace
            else [1] * 4
        )
        trace.append(tuple(prior[j] * emission(j, obs) for j in WORDS))
    return tuple(trace)


def paths(history, kernel):
    """Sum complete latent paths by both endpoints, without filtering."""
    joint = [[0] * 4 for _ in WORDS]
    for states in product(WORDS, repeat=len(history)):
        weight = prod(kernel[i][j] for i, j in pairwise(states))
        if weight:
            weight *= prod(emission(i, obs) for i, obs in zip(states, history))
            joint[states[0]][states[-1]] += weight
    return joint


def toggle(history, trace, kernel, index, mask):
    edited = history[:index] + (history[index] ^ mask,) + history[index + 1 :]
    return edited, forward(edited, kernel, trace[:index])


def verify_edits(traces, kernel):
    """Check all directed edits, undo and redo against independent cold traces."""
    checks = 0
    for original, trace in traces.items():
        for index, mask in product(range(len(original)), (2, 1)):
            current, saved = original, trace
            edited = list(original)
            edited[index] ^= mask
            for phase, expected in enumerate((tuple(edited), original, tuple(edited))):
                current, saved = toggle(current, saved, kernel, index, mask)
                if current != expected or saved != traces[expected]:
                    raise AssertionError((original, index, mask, phase))
                checks += 1
    return checks


def metrics(groups):
    """MAP defaults to zero on ties. The selective policy abstains only there."""
    total = hits = ties = positives = 0
    error = Fraction()
    for zero, one in groups.values():
        mass = zero + one
        total += mass
        hits += max(zero, one)
        positives += mass if one > zero else 0
        ties += mass if one == zero else 0
        # Sum of squared errors weighted by true outcome, with p = one/mass.
        error += Fraction(zero * one, mass)
    decided = total - ties
    return {
        "groups": len(groups),
        "hit": str(Fraction(hits, total)),
        "brier": str(error / total),
        "predictOne": str(Fraction(positives, total)),
        "abstain": str(Fraction(ties, total)),
        "coverage": str(Fraction(decided, total)),
        "hitGivenDecision": str(Fraction(hits - ties // 2, decided))
        if decided
        else None,
    }


def order_report(by_counts):
    varying = splits = 0
    witness = None
    for (y, ns, nc), rows in by_counts.items():
        low, high = min(rows), max(rows)
        varying += low[0] != high[0]
        if low[0] < Fraction(1, 2) < high[0]:
            splits += 1
            if witness is None:
                witness = {
                    "Y": f"{y:02b}",
                    "sumS": ns,
                    "sumC": nc,
                    "strict": [
                        {"S": s, "C": c, "pOne": str(p)} for p, s, c in (low, high)
                    ],
                }
    return {"varyingPosterior": varying, "strictSplits": splits, "witness": witness}


def evaluate(flip_r, flip_g):
    kernel = transition(flip_r, flip_g)
    traces = {}
    names = ("ordered", "counts", "last", "sOnly", "none")
    views = {name: defaultdict(lambda: [0, 0]) for name in names}
    by_counts = defaultdict(list)
    s_laws = defaultdict(lambda: [0, 0])
    sc_distance = 0
    queries = [[query(i, y) for i in WORDS] for y in WORDS]
    # Conditional on a fixed initial state: four emissions, three transitions,
    # and the terminal query. The unconditional model adds four prior states.
    scale = 16**STEPS * 64 ** (STEPS - 1) * 64
    for history in product(WORDS, repeat=STEPS):
        trace = forward(history, kernel)
        joint = paths(history, kernel)
        if trace[-1] != tuple(map(sum, zip(*joint))):
            raise AssertionError(("filter", history))
        traces[history] = trace
        s = "".join(str(obs >> 1) for obs in history)
        c = "".join(str(obs & 1) for obs in history)
        for y, q in enumerate(queries):
            masses = [
                sum(trace[-1][i] * q[i][answer] for i in WORDS) for answer in (0, 1)
            ]
            counts = (y, s.count("1"), c.count("1"))
            keys = ((y, history), counts, (y, history[-1]), (y, s), (y,))
            for name, key in zip(names, keys, strict=True):
                bucket = views[name][key]
                bucket[0] += masses[0]
                bucket[1] += masses[1]
            by_counts[counts].append((Fraction(masses[1], sum(masses)), s, c))

            # Marginalize the answer. Y remains part of both observation laws.
            pair = [sum(joint[k][i] * sum(q[i]) for i in WORDS) for k in STARTS]
            sc_distance += abs(pair[0] - pair[1])
            for j in (0, 1):
                s_laws[y, s][j] += pair[j]

    if tuple(map(sum, zip(*s_laws.values()))) != (scale, scale):
        raise AssertionError("conditional normalization")
    s_distance = sum(abs(a - b) for a, b in s_laws.values())
    if s_distance or not 0 < sc_distance <= 2 * scale:
        raise AssertionError("initial-state identifiability")
    for groups in views.values():
        if sum(map(sum, groups.values())) != 4 * scale:
            raise AssertionError("unconditional normalization")
    scores = {name: metrics(groups) for name, groups in views.items()}
    order = order_report(by_counts)
    if flip_r == flip_g == 0 and order["varyingPosterior"]:
        raise AssertionError("static count sufficiency")
    return {
        "flipR": str(Fraction(flip_r, 8)),
        "flipG": str(Fraction(flip_g, 8)),
        "tvSY": str(Fraction(s_distance, 2 * scale)),
        "tvSCY": str(Fraction(sc_distance, 2 * scale)),
        "views": scores,
        "order": order,
        "checks": {
            "filterVsPaths": len(traces),
            "editUndoRedo": verify_edits(traces, kernel),
        },
    }


def run():
    return {
        "experiment": "BINNACLE",
        "steps": STEPS,
        "initialRGForTV": [f"{i:02b}" for i in STARTS],
        "cases": [evaluate(r, g) for r, g in product((0, 1), repeat=2)],
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
