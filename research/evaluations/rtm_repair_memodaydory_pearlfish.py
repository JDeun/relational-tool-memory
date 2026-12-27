"""PEARLFISH. What does a device-specific history retain for a final probe?

For each command remove min(n+, n-) opposite pairs. The integer likelihood
loses a common factor of seven per removed pair, so the six signed differences
preserve normalized inference. Conditional on the past and present polarities
the devices are independent. Sum each device's two weights before combining
the devices. A new reading modifies one of these two factors only.

An optimal action based only on a summary exists exactly when every class
has a nonempty intersection of optimal sets. Distinct sets need not conflict.
Even pairwise overlap does not in general imply a common action.
"""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, combinations_with_replacement, product
from math import comb
from typing import NamedTuple

SIGNS = (1, -1)
COMMANDS = ("H0", "H1", "N0", "N1", "R0", "R1")
ACTIONS = ("stop", *COMMANDS[2:])
FULL = (1 << len(ACTIONS)) - 1
HIDDEN = tuple(product(SIGNS, repeat=4))
PAIRS = tuple(product(SIGNS, repeat=2))
SUMMARY = ("six", "pooled", "mean")


def hidden_bank():
    rows = []
    for old, now, d0, d1 in HIDDEN:
        prior = (13 if old == now else 3) * (11 if d0 > 0 else 5) * (7 if d1 > 0 else 1)
        signs = (old * d0, old * d1, now * d0, now * d1, d0, d1)
        rows.append((prior, signs))
    if sum(p for p, _ in rows) != 4096:
        raise ArithmeticError("prior")
    matching = tuple(
        tuple(i for i, (_, bits) in enumerate(rows) if bits[e // 2] == SIGNS[e % 2])
        for e in range(12)
    )
    groups = tuple(tuple(i for i, h in enumerate(HIDDEN) if h[1] == s) for s in SIGNS)
    positive = tuple(
        tuple(tuple(i for i in group if rows[i][1][j] > 0) for group in groups)
        for j in range(6)
    )
    return tuple(p for p, _ in rows), matching, groups, positive


class Law(NamedTuple):
    hidden: tuple
    pairs: tuple
    current: tuple
    joint: tuple


def explicit(history, bank):
    """Multiply each receipt into all 16 hypotheses on its original scale."""
    prior, matching, groups, positive = bank
    weights = list(prior)
    for event in history:
        for idx in matching[event]:
            weights[idx] *= 7
    pairs = tuple(sum(weights[i : i + 4]) for i in range(0, 16, 4))
    current = tuple(sum(weights[i] for i in group) for group in groups)
    joint = []
    for sets in positive:
        plus = tuple(
            m + 6 * sum(weights[i] for i in ids)
            for m, ids in zip(current, sets, strict=True)
        )
        minus = tuple(8 * m - p for m, p in zip(current, plus, strict=True))
        joint.append((*plus, *minus))
    return Law(tuple(weights), pairs, current, tuple(joint))


def compress(history):
    n = [0] * 12
    for event in history:
        n[event] += 1
    d = tuple(n[i] - n[i + 1] for i in range(0, 12, 2))
    cancelled = sum(min(n[i], n[i + 1]) for i in range(0, 12, 2))
    return d, 7**cancelled


@cache
def device(index, old, now, h, n, r):
    """Two latent polarity masses for a device after cancellation."""
    positive, negative = ((11, 5), (7, 1))[index]
    scores = (old * h, now * n, r)
    return positive * 7 ** sum(max(x, 0) for x in scores), negative * 7 ** sum(
        max(-x, 0) for x in scores
    )


@cache
def factored(d):
    joint = [[0] * 4 for _ in COMMANDS]
    current = [0, 0]
    pairs = []
    hidden = []
    for old, now in PAIRS:
        factor = 13 if old == now else 3
        col = int(now < 0)
        devices = [device(i, old, now, d[i], d[i + 2], d[i + 4]) for i in range(2)]
        pair = factor * sum(devices[0]) * sum(devices[1])
        pairs.append(pair)
        current[col] += pair
        # Reconstruct individual state masses only for verification.
        hidden.extend(factor * a * b for a, b in product(*devices))
        for i, weights in enumerate(devices):
            other = factor * sum(devices[1 - i])
            for j, phase in enumerate((old, now, 1)):
                plus, minus = weights if phase > 0 else weights[::-1]
                out = joint[2 * j + i]
                out[col] += other * (7 * plus + minus)
                out[col + 2] += other * (plus + 7 * minus)
    return Law(tuple(hidden), tuple(pairs), tuple(current), tuple(map(tuple, joint)))


def reconcile(actual, small, scale):
    for left, right in zip(actual[:3], small[:3], strict=True):
        if left != tuple(scale * v for v in right):
            raise ArithmeticError("state or polarity posterior")
    for left, right in zip(actual.joint, small.joint, strict=True):
        if left != tuple(scale * v for v in right) or sum(left) != 8 * sum(
            actual.current
        ):
            raise ArithmeticError("predictive and current-polarity joint probabilities")


def terminal(plus, minus):
    # Units of a quarter of a hit. Abstention gets 3/4.
    return max(3 * (plus + minus), 4 * plus, 4 * minus)


def values(current, joint):
    """Utilities on a shared denominator 32 times total evidence."""
    mass = sum(current)
    stop = 8 * terminal(*current)
    return (stop, *(terminal(a, b) + terminal(c, e) - mass for a, b, c, e in joint[2:]))


def optimal_mask(scores):
    best = max(scores)
    return sum(1 << i for i, s in enumerate(scores) if s == best)


def describe(history):
    d, _ = compress(history)
    law = factored(d)
    total = sum(law.current)
    scores = values(law.current, law.joint)
    return {
        "events": [[COMMANDS[e // 2], SIGNS[e % 2]] for e in history],
        "differences": d,
        "pooled": [d[i] + d[i + 1] for i in (0, 2, 4)],
        "mean": Q(law.current[0] - law.current[1], total),
        "utilities": [Q(u, 32 * total) for u in scores],
        "optimal": [
            a for a, s in zip(ACTIONS, scores, strict=True) if s == max(scores)
        ],
    }


def intersection(masks):
    common = FULL
    for mask in masks:
        common &= mask
    return common


def conflicts(groups):
    """Each class maps distinct optimal masks to (count, representative)."""
    counts = Counter(
        dict.fromkeys(
            (
                "classes",
                "multiple_histories",
                "different_sets",
                "different_first",
                "disjoint_classes",
                "disjoint_history_pairs",
                "empty_intersection",
                "histories_in_empty_classes",
                "pairwise_overlap_but_empty",
            ),
            0,
        )
    )
    examples = {}
    for entries in groups.values():
        size = sum(v[0] for v in entries.values())
        counts["classes"] += 1
        counts["multiple_histories"] += int(size > 1)
        if len(entries) == 1:
            continue
        counts["different_sets"] += 1
        counts["different_first"] += int(len({m & -m for m in entries}) > 1)
        if intersection(entries):
            continue
        counts["empty_intersection"] += 1
        counts["histories_in_empty_classes"] += size
        pair = None
        for a, b in combinations(entries, 2):
            if not a & b:
                counts["disjoint_history_pairs"] += entries[a][0] * entries[b][0]
                pair = pair or (a, b)
        if pair:
            counts["disjoint_classes"] += 1
            if "disjoint" not in examples:
                examples["disjoint"] = [describe(entries[m][1]) for m in pair]
        else:
            counts["pairwise_overlap_but_empty"] += 1
            if "pairwise_overlap_but_empty" not in examples:
                masks = list(entries)
                for m in list(masks):
                    if not intersection(k for k in masks if k != m):
                        masks.remove(m)
                examples["pairwise_overlap_but_empty"] = [
                    describe(entries[m][1]) for m in masks
                ]
    return counts, examples


def length(n, bank):
    groups = {label: defaultdict(dict) for label in SUMMARY}
    actions = Counter()
    total = 0
    for history in combinations_with_replacement(range(12), n):
        total += 1
        d, scale = compress(history)
        law = factored(d)
        reconcile(explicit(history, bank), law, scale)
        positive, negative = law.current
        key = (
            d,
            tuple(d[i] + d[i + 1] for i in (0, 2, 4)),
            Q(positive - negative, positive + negative),
        )
        mask = optimal_mask(values(law.current, law.joint))
        actions[ACTIONS[(mask & -mask).bit_length() - 1]] += 1
        for label, summary in zip(SUMMARY, key, strict=True):
            bucket = groups[label][summary]
            bucket.setdefault(mask, [0, history])[0] += 1
    if total != comb(n + 11, 11):
        raise ArithmeticError("multiset count")
    rows = {}
    examples = {}
    for label, buckets in groups.items():
        rows[label], examples[label] = conflicts(buckets)
    if rows["six"]["different_sets"]:
        raise ArithmeticError("six-count summary lost an action")
    return {
        "length": n,
        "histories": total,
        "ordered_actions": actions,
        "groups": rows,
        "examples": examples,
    }


def study():
    bank = hidden_bank()
    rows = [length(n, bank) for n in range(7)]
    totals = {}
    examples = {}
    for label in SUMMARY:
        totals[label] = {
            key: sum(row["groups"][label][key] for row in rows)
            for key in rows[0]["groups"][label]
        }
        examples[label] = {}
        for row in rows:
            for kind, example in row["examples"][label].items():
                examples[label].setdefault(kind, example)
    count = sum(r["histories"] for r in rows)
    return {
        "histories": count,
        "state_checks": 16 * count,
        "predictive_sign_checks": 12 * count,
        "joint_cells_checked": 24 * count,
        "actions": ACTIONS,
        "commands": COMMANDS,
        "by_length": rows,
        "totals": totals,
        "first_witnesses": examples,
        "proof": __doc__,
        "scope": "No comparisons across lengths. Disjoint pairs are unordered pairs of unweighted multiset histories. Different first uses the displayed action order for ties. Six differences suffice for inference. Editing requires the old event to be supplied or retained, and they do not locate an event by index.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, allow_nan=False, separators=(",", ":"), default=str
        )
    )
