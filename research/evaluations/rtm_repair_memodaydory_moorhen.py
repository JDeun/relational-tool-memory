"""MOORHEN. Exact stopping certificates for two commands on an eighths grid."""

import json
from itertools import product

D = 8
GRID = range(D + 1)
HALF = D**3 // 2
ORDERS = ("A", "B", "likely")
# The first rule is unconditional after an inconclusive first read.
THRESHOLDS = {"always": 0, "3/4": 6, "7/8": 7, "1": 8}


def score(q, a, b, u, v):
    """Numerator over 512. An exact half is classified as zero."""
    return D * D * u + (v - u) * ((D - q) * a + q * b)


def decide(q, a, b, u, v, first, threshold=None):
    """Return decision, reads and optional midpoint score for a forced stop."""
    # A convex combination of u and v needs no command when both agree.
    if (u > D // 2) == (v > D // 2):
        return int(u > D // 2), 0, None
    if first == "A":
        lo, hi = score(q, a, 0, u, v), score(q, a, D, u, v)
    elif first == "B":
        lo, hi = score(q, 0, b, u, v), score(q, D, b, u, v)
    else:
        raise ValueError(first)
    # The affine function can be decreasing. Comparing the two decisions
    # certifies the entire continuous interval, including its endpoints.
    if (lo > HALF) == (hi > HALF):
        return int(lo > HALF), 1, None
    if threshold is not None and max(q, D - q) >= threshold:
        midpoint = (lo + hi) // 2
        return int(midpoint > HALF), 1, midpoint
    return int(score(q, a, b, u, v) > HALF), 2, None


def counters():
    return {
        "cases": 0,
        "ties": 0,
        "orders": {
            k: {"reads": 0, "errors": 0, "histogram": [0, 0, 0]} for k in ORDERS
        },
        "forced": {
            k: {
                "reads": 0,
                "saved_reads": 0,
                "errors": 0,
                "false_positive": 0,
                "false_negative": 0,
                "errors_on_truth_tie": 0,
                "errors_on_midpoint_tie": 0,
            }
            for k in THRESHOLDS
        },
    }


def panel(q, u, v, examples):
    """One row fixes the source posterior and both endpoints."""
    row = counters()
    likely = "A" if q <= D // 2 else "B"
    # Recompute truth by expanding the two branches separately. Row/column
    # scans check that no earlier stopping opportunity was missed.
    truth = [
        [(D - q) * ((D - a) * u + a * v) + q * ((D - b) * u + b * v) for b in GRID]
        for a in GRID
    ]
    answers = [[x > HALF for x in line] for line in truth]
    constant = len({x for line in answers for x in line}) == 1
    for a, b in product(GRID, repeat=2):
        target = answers[a][b]
        row["cases"] += 1
        row["ties"] += truth[a][b] == HALF
        if score(q, a, b, u, v) != truth[a][b]:
            raise ArithmeticError("expanded probability mismatch")
        for order in ORDERS:
            first = likely if order == "likely" else order
            pred, reads, _ = decide(q, a, b, u, v, first)
            line = answers[a] if first == "A" else [r[b] for r in answers]
            expected_reads = 0 if constant else 1 if len(set(line)) == 1 else 2
            if reads != expected_reads:
                raise ArithmeticError("nonminimal or uncertified stopping")
            counts = row["orders"][order]
            counts["reads"] += reads
            counts["histogram"][reads] += 1
            counts["errors"] += pred != target
        for name, threshold in THRESHOLDS.items():
            pred, reads, midpoint = decide(q, a, b, u, v, likely, threshold)
            counts = row["forced"][name]
            counts["reads"] += reads
            counts["saved_reads"] += midpoint is not None
            if midpoint is not None:
                expected = truth[a][4] if likely == "A" else truth[4][b]
                if midpoint != expected:
                    raise ArithmeticError("midpoint mismatch")
            if pred != target:
                counts["errors"] += 1
                counts["false_positive"] += pred == 1
                counts["false_negative"] += pred == 0
                counts["errors_on_truth_tie"] += truth[a][b] == HALF
                counts["errors_on_midpoint_tie"] += midpoint == HALF
                if name not in examples:
                    examples[name] = {
                        "q": q,
                        "u": u,
                        "v": v,
                        "a": a,
                        "b": b,
                        "first": likely,
                        "truth": truth[a][b],
                        "midpoint": midpoint,
                        "answer": int(target),
                        "prediction": pred,
                    }
    return row


def merge(total, row):
    for key in ("cases", "ties"):
        total[key] += row[key]
    for family in ("orders", "forced"):
        for k, counts in row[family].items():
            for metric, value in counts.items():
                if metric == "histogram":
                    for i, n in enumerate(value):
                        total[family][k][metric][i] += n
                else:
                    total[family][k][metric] += value


def study():
    total, examples, rows, by_q = counters(), {}, [], []
    comparison = {"fewer": 0, "equal": 0, "more": 0}
    for q in GRID:
        subtotal = counters()
        for u, v in product(GRID, repeat=2):
            row = panel(q, u, v, examples)
            merge(subtotal, row)
            reads = {k: m["reads"] for k, m in row["orders"].items()}
            other = "B" if q <= D // 2 else "A"
            delta = reads["likely"] - reads[other]
            comparison["fewer" if delta < 0 else "more" if delta > 0 else "equal"] += 1
            rows.append({"q": q, "u": u, "v": v, "likely_minus_other": delta, **row})
        merge(total, subtotal)
        by_q.append({"q": q, **subtotal})
    return {
        "summary": {**total, "likely_vs_other_panels": comparison},
        "units": {"q_a_b_u_v": D, "truth_midpoint": D**3},
        "by_q": by_q,
        "rows": rows,
        "counterexamples": examples,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
