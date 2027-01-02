"""TRAVERSE. Fixed-width memory under any number of valid whole-tool edits.

Projecting both mixed-error bins to one preserves posterior odds and
commutes with every legal edit, so a merged histogram rank is sufficient.
Conversely, take representatives with all mixed records in bin 1. Every
path in the merged graph lifts to those representatives by always using
bin 1 for mixed records. Thus its cliques lower-bound the original problem,
even if an implementation can assign several codes to the same history.

The sign code uses odds ratios 161/89 and 311/239 for the two contrasts.
Their log ratio lies between 2 and 5/2. No absolute contrast ratio with
numerator plus denominator at most eight lies strictly inside, so 7/3
induces the same ordering relative to zero. Check every history as well.
"""

import json
from fractions import Fraction
from itertools import combinations, product
from math import comb

import rtm_repair_memodaydory_moondial as mo
import rtm_repair_memodaydory_sundial as su

WEIGHTS = (7, 0, -7, -3, 0, 3)
BINS = (0, 4, 1, 2, 4, 3)
HALF = Fraction(1, 2)


def project(x):
    return (x[0], x[2], x[3], x[5], x[1] + x[4])


def score(x):
    return sum(a * b for a, b in zip(WEIGHTS, x, strict=True))


def sign(v):
    return int(v > 0) - int(v < 0)


def difference(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def move(x, old, new):
    if x[old] <= 0:
        raise ArithmeticError("empty source")
    y = list(x)
    y[old] -= 1
    y[new] += 1
    return tuple(y)


def path(x, y, u, v):
    """For equal differences, transport only the shared residual histogram."""
    if difference(x, y) != difference(u, v):
        raise ValueError("different invariants")
    delta = difference(u, x)
    sources = [i for i, n in enumerate(delta) for _ in range(-n)]
    targets = [i for i, n in enumerate(delta) for _ in range(n)]
    edits = list(zip(sources, targets, strict=True))
    for a, b in edits:
        x, y = move(x, a, b), move(y, a, b)
    if (x, y) != (u, v):
        raise ArithmeticError("invalid transport")
    return edits


def graph(cases, signatures):
    """Pair distinguishability, not equivalence or a sufficient code.

    Common edits preserve d=x-y. All ordered pairs with that d are
    (d_+ + r, d_- + r). Moving units of r suffices to reach any other
    such pair, so a differing output anywhere certifies the whole class.
    Sorted cases orient each nonzero difference consistently.
    """
    if cases != sorted(set(cases)):
        raise ValueError("expected sorted distinct histograms")
    witnesses = {}
    pairs = {}
    for i, j in combinations(range(len(cases)), 2):
        d = difference(cases[i], cases[j])
        pairs.setdefault(d, []).append((i, j))
        if signatures[i] != signatures[j]:
            witnesses.setdefault(d, (i, j))
    masks = [0] * len(cases)
    moves = 0
    for d, members in pairs.items():
        shared = sum(cases[0]) - sum(max(0, k) for k in d)
        k = len(d) - 1
        if len(members) != comb(shared + k, k):
            raise ArithmeticError("incomplete residual simplex")
        a, b = witnesses.get(d, members[0])
        for i, j in members:
            steps = path(cases[i], cases[j], cases[a], cases[b])
            moves = max(moves, len(steps))
            if d in witnesses:
                masks[i] |= 1 << j
                masks[j] |= 1 << i
    return masks, {
        "differences": len(pairs),
        "marked": len(witnesses),
        "max_moves": moves,
        "pairs_checked": comb(len(cases), 2),
        "edges": sum(m.bit_count() for m in masks) // 2,
    }


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def grow(graph, chosen):
    remaining = (1 << len(graph)) - 1
    for i in indices(chosen):
        remaining &= graph[i]
    while remaining:
        i = max(indices(remaining), key=lambda j: (remaining & graph[j]).bit_count())
        chosen |= 1 << i
        remaining &= graph[i]
    return chosen


def improve(graph, chosen):
    """Replace one vertex by two compatible with the rest of the clique."""
    while True:
        swaps = {}
        for j, adj in enumerate(graph):
            if chosen & (1 << j):
                continue
            missing = chosen & ~adj
            if missing.bit_count() != 1:
                continue
            old = swaps.get(missing, 0)
            ok = old & adj
            if ok:
                chosen = grow(graph, (chosen ^ missing) | (1 << j) | (ok & -ok))
                break
            swaps[missing] = old | (1 << j)
        else:
            return chosen


def certificate(graph):
    """Greedy packing gives a lower bound only. Recheck all claimed edges."""
    best = improve(graph, grow(graph, 0))
    for stride in (1, 17, 101, 223):
        remaining = (1 << len(graph)) - 1
        order = sorted(range(len(graph)), key=lambda j: (stride * j) % len(graph))
        while remaining:
            worst = min(
                (j for j in order if remaining & (1 << j)),
                key=lambda j: (graph[j] & remaining).bit_count(),
            )
            if (graph[worst] & remaining).bit_count() == remaining.bit_count() - 1:
                break
            remaining ^= 1 << worst
        attempt = improve(graph, grow(graph, remaining))
        if attempt.bit_count() > best.bit_count():
            best = attempt
    members = list(indices(best))
    if any(not (graph[i] & (1 << j)) for i, j in combinations(members, 2)):
        raise ArithmeticError("invalid certificate")
    return members


def bound(cases, signatures, upper):
    masks, stats = graph(cases, signatures)
    clique = certificate(masks)
    lower = len(clique)
    if lower > upper:
        raise ArithmeticError("contradictory bounds")
    lo, hi = (lower - 1).bit_length(), (upper - 1).bit_length()
    return dict(
        stats,
        clique=clique,
        lower=lower,
        upper=upper,
        bits_lower=lo,
        bits_upper=hi,
        minimum_bits=lo if lo == hi else None,
        signatures=len(set(signatures)),
    )


def study():
    original = dict(mo.histories(8, su.past_bins()))
    merged = {}
    signs = {}
    for x, w in original.items():
        # Normalize by the strictly positive mass at sigma=0.
        posterior_ratios = tuple(Fraction(v, w[1]) for v in w)
        if merged.setdefault(project(x), posterior_ratios) != posterior_ratios:
            raise ArithmeticError("lost posterior information")
        z = score(x)
        if sign(z) != sign(w[2] - w[0]) or signs.setdefault(project(x), z) != z:
            raise ArithmeticError("integer sign mismatch")
    cases = sorted(merged)
    if (len(original), len(cases)) != (1287, 495):
        raise ArithmeticError("incomplete enumeration")
    edits = 0
    for x, i, j, y in mo.edits(original):
        if move(project(x), BINS[i], BINS[j]) != project(y):
            raise ArithmeticError("projection does not commute")
        if score(x) + WEIGHTS[j] - WEIGHTS[i] != score(y):
            raise ArithmeticError("integer update mismatch")
        edits += 1
    if edits != 30 * comb(12, 5):
        raise ArithmeticError("missing edit")
    keys = list(product(su.KINDS, mo.QS))
    trees = {k: su.tree(k) for k in su.KINDS}
    policies = []
    decoder = {}
    for c in cases:
        w = merged[c]
        # Cancel the common denominator before exact tree planning.
        mass = tuple(int(v * w[0].denominator * w[2].denominator) for v in w)
        plans = tuple(mo.policy(trees[k], mass, q) for k, q in keys)
        policies.append(plans)
        value = plans[keys.index(("F", HALF))]
        if decoder.setdefault(sign(signs[c]), value) != value:
            raise ArithmeticError("F needs more than sign")
    values = sorted(set(signs.values()))
    return {
        "study": "TRAVERSE",
        "histograms": len(original),
        "merged": len(cases),
        "edits": edits,
        "index": "Zero-based lexicographic ascending (h0,h2,h3,h5,h1+h4) summing to 8.",
        "certificate": "Every pair of clique indices has a difference also occurring between two unequal signatures. Legal simultaneous edits move their shared counts to that witness.",
        "scope": "Valid old and new bins supplied. Storage excludes the external record log and transition tables. Bounds are for fixed-width code bits.",
        "all": bound(cases, policies, len(cases)),
        "F_half": bound(cases, [decoder[sign(signs[c])] for c in cases], len(values)),
        "weights": WEIGHTS,
        "decoder": decoder,
        "integer_range": [values[0], values[-1]],
        "integer_codes": len(values),
        "offset_bits": (values[-1] - values[0]).bit_length(),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
