"""BITT. Exact row ranks and strict decision collisions for one optional probe."""

import json
from collections import Counter
from itertools import product
from math import comb, prod


def grid(total, cells):
    if cells == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for tail in grid(total - first, cells - 1):
                yield (first,) + tail


def posterior(s):
    """Relative likelihoods of S under the uniform prior, G first then requested R."""
    return tuple(
        prod(1 if g ^ r ^ bit else 3 for r, bit in zip(rs, s))
        for g, *rs in product((0, 1), repeat=len(s) + 1)
    )


def answers(modes, state):
    """Answer index for each of the four displayed inputs, in binary order."""
    g, *rs = state
    tables = ((0, 1, 1), (0, 0, 1))
    result = []
    for display in range(4):
        true_input = display ^ (2 * g)
        index = 0
        for m, r in zip(modes, rs):
            index = 2 * index + (r if true_input == 3 else tables[m][true_input])
        result.append(index)
    return result


def emission(modes, state, s, twice_rho):
    """P(probe=1 | G,R,S) in eighths. On a copied error, C = S xor R."""
    g, *rs = state
    fresh = 1 + 2 * g  # P(G xor fresh error = 1) in quarters
    weights = {
        f"C{m}": 4 * twice_rho * (bit ^ r) + (2 - twice_rho) * fresh
        for m, bit, r in zip(modes, s, rs)
    }
    weights["D"] = 2 * fresh
    return weights


def matrices(modes, s, twice_rho, pi):
    """Each row is a function of q. All matrices share denominator 8 * sum(pi)."""
    n = 2 ** len(modes)
    names = [f"C{m}" for m in modes] + ["D"]
    before = [[0] * 4 for _ in range(n)]
    probes = {name: [[[0] * 4 for _ in range(n)] for _ in range(2)] for name in names}
    for state, mass in zip(product((0, 1), repeat=len(modes) + 1), pi):
        if not mass:
            continue
        weights = emission(modes, state, s, twice_rho)
        for column, answer in enumerate(answers(modes, state)):
            before[answer][column] += 8 * mass
            for name, w in weights.items():
                zero, one = probes[name]
                zero[answer][column] += mass * (8 - w)
                one[answer][column] += mass * w

    if set(map(sum, zip(*before))) != {8 * sum(pi)}:
        raise ArithmeticError("Invalid answer probabilities")
    for zero, one in probes.values():
        if len(set(map(sum, zip(*one)))) != 1:
            raise ArithmeticError("Probe probability depends on q")
        for prior, left, right in zip(before, zero, one):
            if [a + b for a, b in zip(left, right)] != prior:
                raise ArithmeticError("Marginalization failed")
    return before, probes


def rank(rows):
    """Eliminate over the rationals by integer cross multiplication."""
    pivots = {}
    for row in rows:
        for i in range(4):
            x = row[i]
            if x == 0:
                continue
            if i not in pivots:
                pivots[i] = row
                break
            pivot = pivots[i]
            row = [pivot[i] * a - x * b for a, b in zip(row, pivot)]
        if len(pivots) == 4:
            break
    return len(pivots)


def ranks(before, probes):
    base = [[1] * 4] + before
    all_rows = base.copy()
    result = {"before": rank(base)}
    for name, (zero, one) in probes.items():
        result[name] = rank(base + zero + one)
        all_rows.extend(zero + one)
    result["all"] = rank(all_rows)
    return result


def apply(rows, q):
    a, b, c, d = q
    return tuple(a * w + b * x + c * y + d * z for w, x, y, z in rows)


def strict_action(weights):
    # Four times balanced utility awards 4 for both correct, 1 for one correct.
    if len(weights) == 4:
        scores = [
            4 * w + weights[i ^ 1] + weights[i ^ 2] for i, w in enumerate(weights)
        ]
    else:
        scores = weights
    best = max(scores)
    return scores.index(best) if scores.count(best) == 1 else None


def collision(buckets, branches):
    """One strict representative suffices to detect a conflicting strict action."""
    for value, rows in enumerate(branches):
        for prior, qs in buckets.items():
            if len(qs) < 2:
                continue
            first = None
            for q in qs:
                after = apply(rows, q)
                action = strict_action(after)
                if action is None:  # Includes impossible probe outcomes.
                    continue
                if first is None:
                    first = {"q": q, "after": after, "action": action}
                elif first["action"] != action:
                    return {
                        "value": value,
                        "before": prior,
                        "pair": [first, {"q": q, "after": after, "action": action}],
                    }
    return None


def evaluate(modes, family, twice_rho, qs):
    names = [f"C{m}" for m in modes] + ["D"]
    stages = ["before", *names, "all"]
    hist = {name: Counter() for name in stages}
    gains = {name: Counter() for name in stages[1:]}
    examples = dict.fromkeys(names)
    by_s = {}
    for s in product((0, 1), repeat=len(modes)):
        cells = 2 ** (len(modes) + 1)
        uniform = family == "uniformPrior"
        states = [posterior(s)] if uniform else grid(4, cells)
        patterns = Counter()
        for pi in states:
            before, probes = matrices(modes, s, twice_rho, pi)
            dims = ranks(before, probes)
            patterns[tuple(dims[name] for name in stages)] += 1
            for name, dim in dims.items():
                hist[name][dim] += 1
                if name != "before":
                    gains[name][dim - dims["before"]] += 1

            # Equal ranks imply every post-probe row is determined by the base.
            # Otherwise group by exact pre-probe masses, once for all probes.
            buckets = None
            for name in names:
                if examples[name] is not None or dims[name] == dims["before"]:
                    continue
                if buckets is None:
                    buckets = {}
                    for q in qs:
                        buckets.setdefault(apply(before, q), []).append(q)
                witness = collision(buckets, probes[name])
                if witness:
                    examples[name] = {"s": s, "pi": pi, **witness}
        if sum(patterns.values()) != (1 if uniform else comb(4 + cells - 1, 4)):
            raise ArithmeticError("Incomplete posterior enumeration")
        key = "".join(map(str, s))
        by_s[key] = [
            list(pattern) + [count] for pattern, count in sorted(patterns.items())
        ]
    count = sum(hist["before"].values())
    return {
        "request": "joint" if len(modes) == 2 else f"single{modes[0]}",
        "family": family,
        "rho": ("0", "1/2", "1")[twice_rho],
        "cases": count,
        "marginalizationChecks": count * len(names),
        "ranks": hist,
        "increments": gains,
        "patternColumns": stages + ["count"],
        "patternsByS": by_s,
        "strictWitnesses": examples,
    }


def run():
    qs = tuple(grid(8, 4))
    if len(qs) != comb(11, 3):
        raise ArithmeticError("Incomplete input grid")
    return {
        "experiment": "BITT",
        "qCount": len(qs),
        "qDenominator": 8,
        "order": "Binary order for displayed inputs, (G, requested R), and answers.",
        "weights": "Normalize pi, before and after by their own sums.",
        "results": [
            evaluate(modes, family, twice_rho, qs)
            for modes in ((0,), (1,), (0, 1))
            for family in ("uniformPrior", "denominator4")
            for twice_rho in range(3)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
