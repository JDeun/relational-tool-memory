"""BIRCH. Learn associations and one residual dependence from anonymous observations."""

import json
import sys
from collections import Counter
from itertools import combinations, product
from math import fsum, log, prod, sqrt
from pathlib import Path

SIGNS = (-1, 1)
CONDITIONS = tuple(product(SIGNS, repeat=3))
PORTS = tuple(range(7))
PAIRS = tuple(combinations(PORTS, 2))
TERMS = tuple(
    "".join(group) for size in (1, 2, 3) for group in combinations("XYR", size)
)


def split(rows, half=512):
    """Preserve original order within each controlled setting."""
    groups = {c: [] for c in CONDITIONS}
    for row in rows:
        if len(row) != 10 or any(x not in SIGNS for x in row):
            raise ValueError("expected ten signs")
        groups[tuple(row[:3])].append(tuple(row[3:]))
    if half < 1 or any(len(data) != 2 * half for data in groups.values()):
        raise ValueError("unbalanced panel")
    return (
        {c: g[:half] for c, g in groups.items()},
        {c: g[half:] for c, g in groups.items()},
    )


def associations(groups):
    """All seven nonconstant Walsh terms are centered in the balanced design."""
    totals = {c: tuple(map(sum, zip(*rows, strict=True))) for c, rows in groups.items()}
    n = sum(map(len, groups.values()))
    factors = {
        c: {
            term: prod(dict(zip("RXY", c, strict=True))[letter] for letter in term)
            for term in TERMS
        }
        for c in groups
    }
    findings = []
    for j in PORTS:
        bias = sum(row[j] for row in totals.values())
        denominator = sqrt(n * n - bias * bias)
        sums = {
            term: sum(row[j] * factors[c][term] for c, row in totals.items())
            for term in TERMS
        }
        best = max(TERMS, key=lambda k: abs(sums[k]))
        findings.append(
            {
                "port": j,
                "term": best if sums[best] else None,
                "polarity": (sums[best] > 0) - (sums[best] < 0),
                "sign_hit": (n + abs(sums[best])) / (2 * n),
                "correlations": {
                    k: v / denominator if denominator else None for k, v in sums.items()
                },
                "cross_products": sums,
            }
        )
    return findings


def counts(rows, ports):
    return Counter(tuple(row[idx] for idx in ports) for row in rows)


def mi(rows, pair):
    """Unsmoothed empirical mutual information in one R,X,Y cell."""
    a, b = pair
    left = Counter(row[a] for row in rows)
    right = Counter(row[b] for row in rows)
    n = len(rows)
    return fsum(
        cnt / n * log(cnt * n / (left[x] * right[y]))
        for (x, y), cnt in sorted(counts(rows, pair).items())
    )


def select(train, r):
    panel = [rows for c, rows in train.items() if c[0] == r]
    values = {p: fsum(mi(rows, p) for rows in panel) / len(panel) for p in PAIRS}
    best = max(PAIRS, key=values.get)
    return {
        "pair": best,
        "mi": values[best],
        "candidates": [{"pair": p, "mi": values[p]} for p in PAIRS],
    }


def nll(train, diagnostic, ports):
    """Half a count for each possible outcome of the specified factor."""
    fitted = counts(train, ports)
    total = 2 * len(train) + 2 ** len(ports)
    return fsum(
        cnt * log(total / (2 * fitted[word] + 1))
        for word, cnt in sorted(counts(diagnostic, ports).items())
    )


def losses(train, diagnostic, pair):
    singles = [nll(train, diagnostic, (j,)) for j in PORTS]
    return {
        "independent": fsum(singles),
        "pair": nll(train, diagnostic, pair)
        + fsum(v for j, v in enumerate(singles) if j not in pair),
        "joint": nll(train, diagnostic, PORTS),
    }


def analyze(device, half=512):
    train, diagnostic = split(device["rows"], half)
    dependence = {str(r): select(train, r) for r in SIGNS}
    per_cell = {
        c: losses(data, diagnostic[c], dependence[str(c[0])]["pair"])
        for c, data in train.items()
    }

    def aggregate(group):
        return {
            key: fsum(per_cell[c][key] for c in group) / (half * len(group))
            for key in ("joint", "independent", "pair")
        }

    return {
        "seed": device["seed"],
        "train_n": 8 * half,
        "diagnostic_n": 8 * half,
        "discoveries": associations(train),
        "dependence": dependence,
        "loss": aggregate(CONDITIONS),
        "by_r": {
            str(r): aggregate([c for c in CONDITIONS if c[0] == r]) for r in SIGNS
        },
    }


if __name__ == "__main__":
    devices = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([analyze(z) for z in devices], sort_keys=True, allow_nan=False))
