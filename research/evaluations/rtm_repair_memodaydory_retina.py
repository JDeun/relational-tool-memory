"""RETINA. Exact single-query paths through an upper-clipped rank-one write."""

import json
from bisect import bisect_left, bisect_right
from fractions import Fraction as Q
from itertools import pairwise
from typing import NamedTuple

REVISION = (Q(0), Q(1, 4), Q(1), Q(1, 4), Q(1), Q(0))


class Layout(NamedTuple):
    knots: tuple
    members: tuple


class Column(NamedTuple):
    knots: tuple
    lines: tuple


def geometry(state, u, v):
    """Column-local crossing times, independent of the read direction."""
    if (
        not u
        or not v
        or len(state) != len(u)
        or any(len(row) != len(v) for row in state)
    ):
        raise ValueError("shape")
    if min(u) < 0 or min(v) < 0 or any(not 0 <= x <= 1 for row in state for x in row):
        raise ValueError("write domain")
    cols = []
    for j, right in enumerate(v):
        groups = {}
        for i, left in enumerate(u):
            weight = left * right
            if weight:
                at = Q(1 - state[i][j], weight)
                groups.setdefault(at, []).append(i)
        knots = tuple(sorted(groups))
        cols.append(Layout(knots, tuple(tuple(groups[t]) for t in knots)))
    return tuple(cols)


def compile_query(state, u, v, layout, q):
    """Stream row contributions into a finite set of affine pieces.

    At knot h the departing slope w adds h*w to the intercept. This
    maintains continuity even at simultaneous crossings or signed reads.
    """
    if len(q) != len(u):
        raise ValueError("query length")
    weighted = (
        tuple(x * y for x, y in zip(q, u, strict=True))
        if any(g.knots for g in layout)
        else ()
    )
    output = []
    for j, (right, g) in enumerate(zip(v, layout, strict=True)):
        base = sum(x * row[j] for x, row in zip(q, state, strict=True))
        losses = [right * sum(weighted[i] for i in group) for group in g.members]
        slope = sum(losses, Q(0))
        lines = [(base, slope)]
        for at, loss in zip(g.knots, losses, strict=True):
            base += at * loss
            slope -= loss
            lines.append((base, slope))
        if slope:
            raise ArithmeticError("nonzero terminal slope")
        output.append(Column(g.knots, tuple(lines)))
    return tuple(output)


def coefficients(reader, t, right=True):
    locate = bisect_right if right else bisect_left
    return tuple(col.lines[locate(col.knots, t)] for col in reader)


def read(reader, t, right=True):
    return tuple(a + b * t if b else a for a, b in coefficients(reader, t, right))


def reference(state, u, v, q, t):
    """Materialize the full clipped matrix for validation only."""
    written = tuple(
        tuple(min(Q(1), x + t * left * right) for x, right in zip(row, v, strict=True))
        for row, left in zip(state, u, strict=True)
    )
    return tuple(
        sum(s * r for s, r in zip(q, col, strict=True))
        for col in zip(*written, strict=True)
    )


def local_line(state, u, v, q, t):
    """Derive the affine line on an open interval from per-cell saturation."""
    out = []
    for j, y in enumerate(v):
        base = slope = 0
        for row, x, z in zip(state, u, q, strict=True):
            if row[j] + t * x * y >= 1:
                base += z
            else:
                base += z * row[j]
                slope += z * x * y
        out.append((base, slope))
    return tuple(out)


def resources(layout, n):
    m = len(layout)
    k = sum(len(g.knots) for g in layout)
    p = sum(len(group) for g in layout for group in g.members)
    return {
        "source_scalars": n * m + n + m,
        "cells": n * m,
        "moving_cells": p,
        "knots": k,
        "merged": p - k,
        "tied_groups": sum(len(group) > 1 for g in layout for group in g.members),
        "zero_knots": sum(Q(0) in g.knots for g in layout),
        "geometry_products": n * m,
        "geometry_divisions": p,
        "geometry_scalars": k,
        "geometry_indices": m + k + p,
        "per_query_scalars": 2 * (k + m),
        "reusable_total_scalars": n * m + n + m + k + 2 * (k + m),
        "fixed_reader_scalars": k + 2 * (k + m),
        "fixed_reader_indices": m,
        "new_query_products": n * m + (n if p else 0) + 2 * k,
        "max_lookup_products": sum(bool(g.knots) for g in layout),
        "max_lookup_comparisons": sum(len(g.knots).bit_length() for g in layout),
    }


def example(n, m):
    u = (Q(1, 2), Q(1), Q(0), Q(1, 4), Q(3, 4), Q(1, 8), Q(5, 8), Q(7, 8))[:n]
    v = (Q(1), Q(1, 2), Q(0), Q(1, 4), Q(3, 4), Q(1, 8), Q(5, 8), Q(7, 8))[:m]
    corner = ((Q(3, 4), Q(1)), (Q(1, 2), Q(3, 4)), (Q(1, 3), Q(1, 5)))
    state = tuple(
        tuple(
            corner[i][j] if i < 3 and j < 2 else Q((i + 1) * (j + 2) % 9, 8)
            for j in range(m)
        )
        for i in range(n)
    )
    return state, u, v


def validate(state, u, v, layout, q, knots):
    reader = compile_query(state, u, v, layout, q)
    probes = (
        [Q(0)]
        if not knots
        else [knots[0] - 1, *((a + b) / 2 for a, b in pairwise(knots)), knots[-1] + 1]
    )
    # Each side is affine between consecutive knots. Matching both
    # coefficients proves equality everywhere on each open interval.
    for t in probes:
        if coefficients(reader, t) != local_line(state, u, v, q, t):
            raise ArithmeticError("interval")
    for t in knots:
        if read(reader, t, False) != read(reader, t):
            raise ArithmeticError("boundary")
    for t in (*probes, *knots, *REVISION):
        if read(reader, t) != reference(state, u, v, q, t):
            raise ArithmeticError("materialized comparison")
    answers = [read(reader, t) for t in REVISION]
    if answers[:3] != [answers[5], answers[3], answers[4]]:
        raise ArithmeticError("revision")
    return reader, answers


def evaluate(n, m, zero):
    state, u, v = example(n, m)
    if zero:
        u = (Q(0),) * n
    layout = geometry(state, u, v)
    knots = sorted({x for col in layout for x in col.knots})
    convex = tuple(Q(2 * (i + 1), n * (n + 1)) for i in range(n))
    orthogonal = (Q(2), Q(-1)) + (Q(0),) * (n - 2)
    if sum(x * y for x, y in zip(orthogonal, u, strict=True)):
        raise ArithmeticError("direction")
    readers = []
    observed = {}
    for name, q in (("convex", convex), ("orthogonal", orthogonal)):
        reader, answers = validate(state, u, v, layout, q, knots)
        readers.append(reader)
        observed[name] = {
            "q": q,
            "baseline": answers[0],
            "write": answers[1],
            "corrected": answers[2],
            "products_at_write": sum(
                bool(s) for _, s in coefficients(reader, REVISION[1])
            ),
            "correction_changes": answers[1] != answers[2],
        }
        if observed[name]["correction_changes"] == zero:
            raise ArithmeticError("missing or spurious correction")
    for i in range(n):
        basis = tuple(Q(int(i == j)) for j in range(n))
        validate(state, u, v, layout, basis, knots)
    if any(a.knots is not b.knots for a, b in zip(*readers, strict=True)):
        raise ArithmeticError("duplicated knots")
    return {
        "shape": [n, m],
        "zero": zero,
        **resources(layout, n),
        "intervals": len(knots) + 1,
        "boundaries": len(knots),
        "basis_queries": n,
        "validated_queries": n + 2,
        "queries": observed,
        "changed_columns": sum(
            a.lines != b.lines for a, b in zip(*readers, strict=True)
        ),
    }


def study():
    return {
        "study": "RETINA",
        "law": "Read q^T min(1,S+t u v^T) with no lower clip. Includes negative t as an extension to nonnegative write strengths.",
        "revision": REVISION,
        "storage": "Packed counts, excluding allocation overhead and transient scratch. Geometry stores a knot per column group, a row ID per moving cell and one count per column and group. Compiled queries share the knots and store intercept and slope for each segment, including zero slopes. A standalone fixed reader needs only knots, column counts and its own lines.",
        "reuse": "Changing t uses binary search and at most one product per column. Changing q reuses the geometry but requires the source and new query coefficients. Source, layout and query slots are separate, with the query input and returned vector excluded. Counts describe this implementation, not an algorithmic lower bound.",
        "checks": "Exact line equality on every interval and continuity at all boundaries. Full matrix comparisons at boundaries, interval probes and six edit steps for both directions and each basis vector.",
        "rows": [evaluate(n, m, z) for n, m in ((3, 2), (8, 8)) for z in (False, True)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
