"""Bit-mask replay and an independent graph-coloring lower bound."""

import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path


def mask_table(n):
    h = Counter()
    end = 1 << n
    for x in range(1, end - 1):
        c = x.bit_count()
        for probe in range(end):
            for t in (0, 1):
                kept = probe if t else probe ^ (end - 1)
                b = (kept & x).bit_count()
                a = kept.bit_count() - b
                if not a + b:
                    continue
                key = c, t, str(Fraction(a, n - c)), str(Fraction(b, c))
                for selector in range(n):
                    if (kept >> selector) & 1:
                        h[key, (x >> selector) & 1] += 1
    return sorted([*key, h[key, 0], h[key, 1]] for key in {k for k, _ in h})


def edges(rows, prob):
    graph = set()
    buckets = defaultdict(list)
    for c, t, p, q, a, b in rows:
        buckets[t, p, q].append((c, a, b))
    for group in buckets.values():
        for (c, a, b), (d, u, v) in combinations(group, 2):
            conflict = a * v != u * b if prob else (a - b) * (u - v) < 0
            if conflict:
                graph.add((min(c, d) - 1, max(c, d) - 1))
    return sorted(graph)


def feasible(n, graph, budget):
    def search(code):
        j = len(code)
        if j == n - 1:
            return True
        forbidden = {code[i] for i, k in graph if k == j}
        return any(search([*code, c]) for c in range(budget) if c not in forbidden)

    return search([])


def audit(pred):
    n = pred["width"]
    rows = mask_table(n)
    if rows != pred["tables"]:
        raise ValueError("Mask counts do not match combinatorial table")
    out = {}
    for name, prob in (("choices", False), ("probabilities", True)):
        graph = edges(rows, prob)
        code = pred["minimal"][name]
        budget = len(set(code))
        if (
            len(code) != n - 1
            or any(code[i] == code[j] for i, j in graph)
            or feasible(n, graph, budget - 1)
        ):
            raise ValueError("Invalid minimum")
        out[name] = {
            "colors": budget,
            "bits": (budget - 1).bit_length(),
            "assignment": code,
            "conflicts": [[u + 1, v + 1] for u, v in graph],
        }
    scores = {}
    worlds = n * (2**n - 2) * 2**n
    for name, group in (
        ("none", lambda c: 0),
        ("majority", lambda c: 2 * c > n),
        ("three", lambda c: (2 * c < n, 2 * c > n)),
        ("count", int),
    ):
        hist = defaultdict(lambda: [0, 0])
        for c, t, p, q, a, b in rows:
            pair = hist[group(c), t, p, q]
            pair[0] += a
            pair[1] += b
        hit = 0
        error = Fraction()
        for u, v in hist.values():
            prob = Fraction(v, u + v)
            hit += v if prob > Fraction(1, 2) else u
            error += u * prob**2 + v * (1 - prob) ** 2
        scores[name] = {
            "worlds": worlds,
            "states": len(hist),
            "correct": hit,
            "brier": str(error / worlds),
        }
    if scores != pred["scores"]:
        raise ValueError("Wrong score")
    return {"scores": scores, "minimum": out, "checked": len(rows)}


if __name__ == "__main__":
    print(
        json.dumps(
            audit(json.loads(Path(sys.argv[1]).read_text())), sort_keys=True, indent=2
        )
    )
