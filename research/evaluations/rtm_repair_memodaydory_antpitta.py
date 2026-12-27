"""ANTPITTA. Exact allocation of observational and forced source probes."""

import json
from itertools import product
from math import comb

TARGETS = ("pair", "C", "E", "CE")
LAWS = tuple(product((1, -1), repeat=2))


def signs(c, e, forced):
    """Positive probability numerator with denominator 8 (ordinary) or 4 (forced)."""
    if forced:
        return 2 + e
    # H and B are marginally balanced. H*B agrees with C*E when both
    # independent 1/4 flips are equal, with probability 10/16.
    return 4 + c * e


def ambiguity_limit(forced):
    """Perfectly identifying the observable equivalence class is an upper bound."""
    classes = {}
    for c, e in LAWS:
        prior = (3 if c == 1 else 1) * (3 if e == 1 else 1)
        key = signs(c, e, forced)
        bucket = classes.setdefault(key, {k: {} for k in TARGETS})
        for k, v in zip(TARGETS, ((c, e), c, e, c * e), strict=True):
            bucket[k][v] = bucket[k].get(v, 0) + prior
    assert len(classes) == 2
    return {
        k: sum(max(group[k].values()) for group in classes.values()) for k in TARGETS
    }


class Forced:
    """Prefix sums of the two exact forced likelihoods, scaled by 4**n."""

    def __init__(self, n):
        self.n = n
        self.plus = [0]
        self.minus = [0]
        self.powers = [3**j for j in range(n + 1)]
        for j in range(n + 1):
            count = comb(n, j)
            self.plus.append(self.plus[-1] + count * self.powers[j])
            self.minus.append(self.minus[-1] + count * self.powers[n - j])
        assert self.plus[-1] == self.minus[-1] == 4**n

    def best(self, a, b, c, d):
        """Sum over counts j of max(a*3^j+b*3^(n-j), c*3^j+d*3^(n-j)).

        Reorder the alternatives by slope for scoring only. A tie contributes
        the same mass to accuracy, regardless of which answer is preferred.
        """
        if a < c:
            a, b, c, d = c, d, a, b
        if b >= d:
            return (a + b) * self.plus[-1]
        lo, hi = 0, self.n + 1
        while lo < hi:
            j = (lo + hi) // 2
            if (a - c) * self.powers[j] >= (d - b) * self.powers[self.n - j]:
                hi = j
            else:
                lo = j + 1
        return (
            (a + b) * self.plus[-1] + (c - a) * self.plus[lo] + (d - b) * self.minus[lo]
        )


def allocation(total, forced):
    """Return MAP hit numerators for each target with common denominator 16*8**total."""
    ordinary = total - forced
    likelihoods = [
        comb(ordinary, k) * 5**k * 3 ** (ordinary - k) for k in range(ordinary + 1)
    ]
    assert sum(likelihoods) == 8**ordinary
    table = Forced(forced)
    pair = c = e = ce = 0
    for plus, minus in zip(likelihoods, reversed(likelihoods), strict=True):
        # Prior-weighted cells (++,+-,-+,--) in this tie order. Columns
        # with positive E multiply 3^j, negative E multiply 3^(forced-j).
        pp, pm, mp, mm = 9 * plus, 3 * minus, 3 * minus, plus
        pair += table.best(max(pp, mp), 0, 0, max(pm, mm))
        c += table.best(pp, pm, mp, mm)
        e += table.best(pp + mp, 0, 0, pm + mm)
        ce += table.best(pp, mm, mp, pm)
    # Each forced likelihood used a denominator 4 instead of 8.
    return {k: v << forced for k, v in zip(TARGETS, (pair, c, e, ce), strict=True)}


def summarize(n):
    den = 16 * 8**n
    grid = [allocation(n, m) for m in range(n + 1)]
    for forced, index in ((False, 0), (True, n)):
        limit = ambiguity_limit(forced)
        assert all(grid[index][k] <= den * limit[k] // 16 for k in TARGETS)

    def rates(row):
        return {k: v / den for k, v in row.items()}

    best = {}
    for k in TARGETS:
        scores = [r[k] for r in grid]
        high = max(scores)
        choices = [i for i, v in enumerate(scores) if v == high]
        lower = max((v for v in scores if v < high), default=None)
        best[k] = {
            "forced": choices,
            "accuracy": high / den,
            "numerator": high,
            "gap_to_next_numerator": None if lower is None else high - lower,
            "rates_at_first": rates(grid[choices[0]]),
        }
    controls = {}
    for name, m in (("ordinary", 0), ("half", n // 2), ("forced", n)):
        controls[name] = {"forced": m, "rates": rates(grid[m]), "numerators": grid[m]}
    return {"n": n, "denominator": den, "best": best, "controls": controls}


def study():
    return {
        "tie_order": LAWS,
        "ambiguity_limits": {
            name: {k: v / 16 for k, v in ambiguity_limit(force).items()}
            for name, force in (("ordinary", False), ("forced", True))
        },
        "rows": [summarize(n) for n in (4, 16, 64, 256)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
