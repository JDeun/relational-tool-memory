"""THREADFIN. Exact eight-cell posterior and one-probe value.

For each cell with counts (n-,n+), factor 7^min(n-,n+) out of both
likelihoods. This common scalar cancels from all normalized moments and
from the free-average/old-maximum likelihood ratio. The remaining factors
depend only on d=n+-n-. The uniform component is now a product measure.
It overlaps the eight old tables; its mass on them must not be subtracted.

If h_i is the true cell sign and z the noisy observation, its likelihood is
(1+3 z h_i/4)/2. The signed posterior numerator for h_j in branch z is
(m_j+3 z C_ij/4)/2. Summing absolute values over the two branches yields
max(|m_j|,3|C_ij|/4). Halve the difference for accuracy, then average over
eight equally likely questions. This value is for one remaining probe only.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import comb, prod
from typing import NamedTuple

CELLS = range(8)
MASKS = tuple(1 << i for i in CELLS)
INPUTS = tuple(product((-1, 1), repeat=2))
ROLES = tuple(product((0, 1), repeat=3))
# Scaling denominator: 8*36*256. Uniform weight per table and extra old mass.
FREE = 36
OLD = tuple(7 * 256 * i for i in range(1, 9))


def signs(role):
    r, a, b = role
    return tuple(
        value for x in INPUTS for value in ((1 - 2 * a) * x[r], (1 - 2 * b) * x[1 - r])
    )


def encode(values):
    return sum(1 << i for i, v in enumerate(values) if v > 0)


class Stats(NamedTuple):
    mass: int
    mean: tuple
    second: tuple
    ratio: Q


def supersets(values):
    """Zeta sum over truth tables containing every positive bit in a mask."""
    out = list(values)
    size = len(out)
    if not size or size & (size - 1):
        raise ValueError("size must be a power of two")
    stride = 1
    while stride < size:
        for start in range(0, size, 2 * stride):
            for i in range(start, start + stride):
                out[i] += out[i + stride]
        stride *= 2
    return out


def bank():
    old = tuple(encode(signs(role)) for role in ROLES)
    prior = [FREE] * 256
    for index, w in zip(old, OLD, strict=True):
        prior[index] += w
    if len(set(old)) != 8 or sum(prior) != 8 * 36 * 256:
        raise ArithmeticError("prior mass")
    matches = tuple(
        tuple(h for h in range(256) if (h >> (e // 2)) & 1 == e % 2) for e in range(16)
    )
    return old, prior, matches


def expanded(history, setup):
    """Baseline: multiply the ledger into each of the 256 likelihoods."""
    old, prior, matches = setup
    likelihood = [1] * 256
    for e in history:
        for h in matches[e]:
            likelihood[h] *= 7
    joint = supersets([p * l for p, l in zip(prior, likelihood, strict=True)])
    total = joint[0]
    yes = [joint[i] for i in MASKS]
    mean = tuple(2 * v - total for v in yes)
    second = tuple(
        tuple(4 * joint[i | j] - 2 * (joint[i] + joint[j]) + total for j in MASKS)
        for i in MASKS
    )
    ratio = Q(sum(likelihood), 256 * max(likelihood[h] for h in old))
    # Direct branch integration from uncentered joint counts. For a noisy
    # positive, the likelihood multiplier is 7 on positive rows, 1 elsewhere.
    before = sum(max(v, total - v) for v in yes)
    gains = []
    for i in MASKS:
        pos = total + 6 * joint[i]
        neg = 8 * total - pos
        correct = 0
        for j in MASKS:
            both = joint[i | j]
            a = joint[j] + 6 * both
            b = 7 * joint[j] - 6 * both
            correct += max(a, pos - a) + max(b, neg - b)
        gains.append(correct - 8 * before)
    return Stats(total, mean, second, ratio), tuple(gains)


def compact(d):
    """Only eight independent cell factors and eight signed permutations."""
    negative = tuple(7 ** max(0, -k) for k in d)
    positive = tuple(7 ** max(0, k) for k in d)
    sums = [positive[i] + negative[i] for i in CELLS]
    diff = [positive[i] - negative[i] for i in CELLS]
    free = prod(sums)
    mu = [FREE * free // sums[i] * diff[i] for i in CELLS]
    c = [
        [FREE * free if i == j else mu[i] // sums[j] * diff[j] for j in CELLS]
        for i in CELLS
    ]
    total = FREE * free
    peak = 0
    for role, extra in zip(ROLES, OLD, strict=True):
        row = signs(role)
        likelihood = prod(positive[i] if row[i] > 0 else negative[i] for i in CELLS)
        peak = max(peak, likelihood)
        w = likelihood * extra
        total += w
        for i, a in enumerate(row):
            signed = a * w
            mu[i] += signed
            for j, b in enumerate(row):
                c[i][j] += signed * b
    return Stats(total, tuple(mu), tuple(map(tuple, c)), Q(free, 256 * peak))


def gains(stats):
    """Numerators; common denominator is 64 times the posterior mass."""
    return tuple(
        sum(
            max(0, 3 * abs(v) - 4 * abs(m))
            for v, m in zip(row, stats.mean, strict=True)
        )
        for row in stats.second
    )


def frequency(history):
    counts = [0] * 16
    for e in history:
        counts[e] += 1
    return tuple(counts)


def differences(counts):
    return tuple(counts[2 * i + 1] - counts[2 * i] for i in CELLS)


def adjust(d, event, amount):
    out = list(d)
    out[event // 2] += amount * (1 if event % 2 else -1)
    return tuple(out)


def audit_edits(histories):
    """Look up every corrected histogram in the fully verified replay table."""
    removed = replacements = 0
    for history, (freq, d) in histories.items():
        for pos, old in enumerate(history):
            short = history[:pos] + history[pos + 1 :]
            counts = list(freq)
            counts[old] -= 1
            delta = adjust(d, old, -1)
            if histories[short] != (tuple(counts), delta):
                raise ArithmeticError("removal replay")
            removed += 1
            for new in range(16):
                if new == old:
                    continue
                counts[new] += 1
                corrected = tuple(sorted((*short, new)))
                updated = adjust(delta, new, 1)
                if histories[corrected] != (tuple(counts), updated):
                    raise ArithmeticError("replacement replay")
                counts[new] -= 1
                replacements += 1
            counts[old] += 1
            if tuple(counts) != freq or adjust(delta, old, 1) != d:
                raise ArithmeticError("restoration")
    return {"deletions": removed, "replacements": replacements, "reinsertions": removed}


def choices(mean, values, freq):
    uncertainty = min(map(abs, mean))
    top = max(values)
    uncertain = tuple(i for i, v in enumerate(mean) if abs(v) == uncertainty)
    best = tuple(i for i, v in enumerate(values) if v == top)
    selected = min(uncertain, key=lambda i: (freq[2 * i] + freq[2 * i + 1], i))
    return (
        uncertain,
        best,
        selected,
        {
            "unavoidable": top - max(values[i] for i in uncertain),
            "worst_tie": top - min(values[i] for i in uncertain),
            "fewest_then_index": top - values[selected],
            "first_index": top - values[uncertain[0]],
        },
    )


def study():
    setup = bank()
    histories = {}
    first = {}
    alias = None
    rows = []
    worst = {}
    aggregate = Counter()
    for length in range(5):
        row = Counter()
        unique = set()
        for history in combinations_with_replacement(range(16), length):
            freq = frequency(history)
            d = differences(freq)
            unique.add(d)
            histories[history] = (freq, d)
            prev = first.setdefault((length, d), history)
            if prev != history and alias is None:
                alias = {"histories": [prev, history], "differences": d}
            full, observed = expanded(history, setup)
            small = compact(d)
            scale = 7 ** sum(min(freq[2 * i], freq[2 * i + 1]) for i in CELLS)
            if (
                full.mass != small.mass * scale
                or full.ratio != small.ratio
                or any(full.mean[i] != scale * small.mean[i] for i in CELLS)
                or any(
                    full.second[i][j] != scale * small.second[i][j]
                    for i in CELLS
                    for j in CELLS
                )
            ):
                raise ArithmeticError("mixture moments or likelihood ratio")
            values = gains(small)
            if tuple(scale * v for v in values) != observed:
                raise ArithmeticError("direct branches versus moment value")
            uncertain, best, selected, loss = choices(small.mean, values, freq)
            if bool(loss["unavoidable"]) != set(uncertain).isdisjoint(best):
                raise ArithmeticError("disjoint optima")
            row["histories"] += 1
            row["all_zero"] += int(max(values) == 0)
            row["disjoint"] += int(loss["unavoidable"] > 0)
            row["tie_only"] += int(loss["unavoidable"] == 0 < loss["worst_tie"])
            row["any_loss"] += int(loss["worst_tie"] > 0)
            row["uncertainty_tie"] += int(len(uncertain) > 1)
            row["gain_tie"] += int(len(best) > 1)
            den = 64 * small.mass
            for name, value in loss.items():
                row[name + "_losses"] += int(value > 0)
                if name not in worst or Q(value, den) > worst[name]["loss"]:
                    worst[name] = {
                        "loss": Q(value, den),
                        "history": history,
                        "uncertain": uncertain,
                        "best": best,
                        "fewest_then_index": selected,
                        "gains": [Q(g, den) for g in values],
                        "means": [Q(m, small.mass) for m in small.mean],
                    }
        if row["histories"] != comb(15 + length, length):
            raise ArithmeticError("incomplete multiset enumeration")
        aggregate.update(row)
        rows.append({"length": length, "distinct_differences": len(unique), **row})
    if (
        alias is None
        or aggregate["any_loss"] != aggregate["disjoint"] + aggregate["tie_only"]
    ):
        raise ArithmeticError("partition or missing count ambiguity")
    return {
        "by_length": rows,
        "total": aggregate,
        "maxima": worst,
        "edits": audit_edits(histories),
        "same_different_counts": alias,
        "moment_checks": len(histories),
        "candidate_checks": 8 * len(histories),
        "input_order": INPUTS,
        "old_role_order": ROLES,
        "proof": __doc__,
        "scope": "Event 2*i is negative and 2*i+1 positive. Cells are input-major then sensor. The 16 counts allow a supplied signed event to be checked and replaced; differences suffice if its old value is supplied and trusted. Neither stores event order or IDs. Repeated occurrences count separately for edit checks. Histories are unweighted multisets. Disjoint means every most-uncertain choice loses. Tie-only means at least one but not all such choices lose.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, allow_nan=False, separators=(",", ":"), default=str
        )
    )
