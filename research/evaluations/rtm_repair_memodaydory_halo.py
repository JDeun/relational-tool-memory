"""HALO. Quantize only the final belief after eight ordered calibrations."""

import json
from fractions import Fraction as Q
from itertools import pairwise
from typing import NamedTuple

import rtm_repair_memodaydory_nadir as n
import rtm_repair_memodaydory_zenith as z

SCALE = 1 << 128


def population():
    # Equal hazard priors and a common denominator allow pooling joint
    # masses before conditioning on the word. Keep equal beliefs separate.
    words = []
    for step, states, _, _ in n.prefixes(z.RATES, n.STEPS):
        if step == n.STEPS:
            words.append(tuple(map(sum, zip(*states.values(), strict=True))))
    expected = 2 * len(z.RATES) * n.SCALE**n.STEPS
    if len(words) != 1 << n.STEPS or sum(map(sum, words)) != expected:
        raise ArithmeticError("calibration population")
    return sorted(words, key=n.posterior)


def uniform(words, width):
    """Right-open equal-width bins except the last. Drop empty bins."""
    occupied = [min(width - 1, width * u // (u + d)) for u, d in words]
    cuts = [i for i, (a, b) in enumerate(pairwise(occupied), 1) if a != b]
    return [0, *cuts, len(words)]


class Cell(NamedTuple):
    u: int
    d: int
    H: int
    checks: int
    audit: int
    net: int

    def error(self):
        # At q = u/(u+d), u*(1-q)**2 + d*q**2 = u*d/(u+d).
        return Q(self.u * self.d, self.u + self.d)


def intervals(words, book):
    """table[j][i] prices the exact pooled posterior of sorted words [i,j)."""
    table = [[]]
    for j in range(1, len(words) + 1):
        row = []
        u = d = 0
        for i in reversed(range(j)):
            u += words[i][0]
            d += words[i][1]
            line = book.raw(Q(u, u + d))
            values = (u * line[k] + d * line[k + 4] for k in range(4))
            row.append(Cell(u, d, *values))
        table.append(row[::-1])
    return table


def trace(parents, end):
    cuts = [end]
    for p in reversed(parents):
        end = p[end]
        cuts.append(end)
    if end:
        raise ArithmeticError("incomplete partition")
    return cuts[::-1]


def error(table, cuts):
    return sum(table[j][i].error() for i, j in pairwise(cuts))


def optimize(table, budgets, *, brier):
    """Exact k-cell partitions. On ties keep the earliest last boundary."""
    size = len(table) - 1
    # Net has one common denominator. For Brier each cell's scaled loss
    # lies in [floor, floor+1). At depth k the uncertainty is < k units.
    # Reconstruct rational losses only when these intervals overlap.
    loss = [
        [SCALE * c.u * c.d // (c.u + c.d) if brier else -c.net for c in row]
        for row in table
    ]
    previous = [0] * (size + 1)
    parents = []
    result = {}
    for k in range(1, max(budgets) + 1):
        parent = [0] * (size + 1)
        current = [0] * (size + 1)
        for j in range(k, size + 1):
            best = k - 1
            value = previous[best] + loss[j][best]
            for i in range(k, j if k > 1 else k):
                candidate = previous[i] + loss[j][i]
                if brier and abs(candidate - value) < k:
                    take = error(table, [*trace(parents, i), j]) < error(
                        table, [*trace(parents, best), j]
                    )
                else:
                    take = candidate < value
                if take:
                    best, value = i, candidate
            current[j] = value
            parent[j] = best
        parents.append(parent)
        previous = current
        if k in budgets:
            result[k] = trace(parents, size)
    return result


def metrics(table, cuts, book):
    if cuts[0] != 0 or cuts[-1] != len(table) - 1:
        raise ValueError("incomplete coverage")
    if any(i >= j for i, j in pairwise(cuts)):
        raise ValueError("nonpositive cell width")
    cells = [table[j][i] for i, j in pairwise(cuts)]
    total = sum(c.u + c.d for c in cells)
    mass = total * book.mass
    row = {
        "active": len(cells),
        "cuts": cuts,
        "accuracy": Q(sum(max(c.u, c.d) for c in cells), total),
        "brier": error(table, cuts) / total,
        "H": Q(sum(c.H for c in cells), 128 * mass),
        "checks": Q(sum(c.checks for c in cells), mass),
        "audit": Q(sum(c.audit for c in cells), mass),
        "net": Q(sum(c.net for c in cells), 128 * mass),
    }
    if row["net"] != row["H"] - n.COST * (1 + row["checks"] + row["audit"]):
        raise ArithmeticError("observation costs")
    return row


def evaluate(words, book, budgets):
    table = intervals(words, book)
    net = optimize(table, budgets, brier=False)
    brier = optimize(table, budgets, brier=True)
    full = metrics(table, list(range(len(words) + 1)), book)
    rows = []
    for k in budgets:
        methods = {"net": net[k], "brier": brier[k], "uniform": uniform(words, k)}
        scored = {m: metrics(table, cuts, book) for m, cuts in methods.items()}
        for method, r in scored.items():
            if not (
                full["net"] >= scored["net"]["net"] >= r["net"]
                and full["brier"] <= scored["brier"]["brier"] <= r["brier"]
                and full["accuracy"] >= r["accuracy"]
                and r["active"] <= k
            ):
                raise ArithmeticError("partition optimum")
            rows.append(
                {
                    "states": k,
                    "method": method,
                    "net_gap": full["net"] - r["net"],
                    "brier_gap": r["brier"] - full["brier"],
                    **r,
                }
            )
    return rows


def study():
    words = population()
    budgets = [1 << i for i in range(n.STEPS + 1)]
    return {
        "study": "HALO",
        "steps": n.STEPS,
        "words": len(words),
        "distinct_beliefs": len(set(map(n.posterior, words))),
        "calibration_cost": n.STEPS * n.COST,
        "rows": evaluate(words, z.compile_book(), budgets),
        "cuts": "Half-open rank boundaries including both endpoints. Sort by U posterior then chronological bit string. DP ties favor the earliest last cut recursively. Uniform labels count only occupied cells.",
        "units": "Accuracy is cause MAP. H is F accuracy. Net deducts report, audit and natural checks. Eight calibrations are priced separately. Gaps are losses relative to the uncompressed mixture. States exclude the codebook and any edit history.",
        "precision": "Integer net. Scaled Brier floors err by less than 2^-128 per cell in unnormalized mass units. Overlapping bounds use rational comparisons. Exact metrics and gaps round only at JSON conversion.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=float, sort_keys=True, separators=(",", ":")))
