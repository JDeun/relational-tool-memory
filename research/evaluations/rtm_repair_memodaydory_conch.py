"""CONCH. Invertible rational column writes and the information needed to undo them."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt

SIGNS = (-1, 1)
QUERY_GRID = tuple(map(Q, range(-2, 3)))
COLUMN_GRID = tuple(map(Q, (-3, -2, -1, Q(-1, 2), 0, Q(1, 2), 1, 2, 3)))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def header(q):
    # First index breaks ties. The finite-grid audit uses unique maxima only.
    if len(q) != 3 or not any(q):
        raise ValueError("a nonzero three-vector is required")
    j = max(range(3), key=lambda k: abs(q[k]))
    i = (j + 1) % 3
    return i, -Q(q[i]) / Q(q[j])


def encode(p, s, meta):
    if s not in SIGNS:
        raise ValueError("expected a sign")
    i, t = meta
    j = (i - 1) % 3
    r = Q(p[i])
    out = list(p)
    out[i] = 2 * s + r / (1 + abs(r))
    out[j] += t * (out[i] - r)
    return tuple(out)


def decode(out, meta):
    i, t = meta
    j = (i - 1) % 3
    s = 1 if out[i] > 0 else -1
    v = Q(out[i]) - 2 * s
    if abs(v) >= 1:
        raise ValueError("not in the open image of the sign map")
    p = list(out)
    p[i] = v / (1 - abs(v))
    p[j] -= t * (out[i] - p[i])
    return tuple(p), s


def exact_root(x):
    x = Q(x)
    if x < 0:
        raise ValueError("negative square")
    r = Q(isqrt(x.numerator), isqrt(x.denominator))
    if r * r != x:
        raise ValueError("root is not rational")
    return r


def baseline():
    # Norm 3/2 on the unchanged column requires radius 5/2. Since q fixes
    # component zero at 3/2, the other two coordinates need norm at least 2.
    # The reverse triangle inequality gives the exact minimum edit 2-r.
    q = (Q(1), Q(0), Q(0))
    other = (Q(3, 2), Q(0), Q(0))
    e = (Q(0), Q(1), Q(0))
    radius = 1 + exact_root(dot(other, other))
    rows = []
    for r in (Q(1, 2), Q(1), Q(3, 2)):
        p = (Q(3, 2), r, Q(0))
        projection = dot(p, e)
        length = exact_root(projection**2 + radius**2 - dot(p, p)) - projection
        out = tuple(x + length * y for x, y in zip(p, e, strict=True))
        if (
            dot(e, q) != 0
            or dot(e, e) != 1
            or projection < 0
            or length != 2 - r
            or dot(q, p) != dot(q, out)
            or dot(out, out) != radius**2
        ):
            raise ArithmeticError("invalid minimum-norm witness")
        rows.append({"p": p, "distance": length, "written": out})
    if len({z["written"] for z in rows}) != 1:
        raise ArithmeticError("no collision")
    return {
        "q": q,
        "other": other,
        "stored_sign": 1,
        "axis": e,
        "radius": radius,
        "read": dot(q, rows[0]["written"]),
        "rows": rows,
    }


def collisions():
    # Make both the written column AND the ordinary read identical. With i and
    # t supplied all nine originals decode; dropping either loses information.
    out = tuple(map(Q, (2, -2, 2)))
    rows = []
    for j, d in product(range(3), SIGNS + (0,)):
        i, k = (j + 1) % 3, (j + 2) % 3
        q = [Q(0)] * 3
        q[j] = out[j]
        q[i] = Q(d)
        q[k] = -q[i] * out[i] / out[k]
        meta = header(q)
        p, s = decode(out, meta)
        if (
            encode(p, s, meta) != out
            or dot(q, p) != 4
            or dot(q, out) != 4
            or not set(p).issubset(COLUMN_GRID)
            or not set(q).issubset(QUERY_GRID)
        ):
            raise ArithmeticError("bad header witness")
        rows.append({"q": tuple(q), "i": i, "ratio": meta[1], "p": p, "sign": s})
    if len({z["p"] for z in rows}) != len(rows):
        raise ArithmeticError("duplicate original")
    same_ratio = [z for z in rows if z["ratio"] == 0]
    same_axis = [z for z in rows if z["i"] == 1]
    if (
        len({z["i"] for z in same_ratio}) != 3
        or len({z["sign"] for z in same_ratio}) != 2
        or len({z["ratio"] for z in same_axis}) != 3
        or len({z["sign"] for z in same_axis}) != 1
    ):
        raise ArithmeticError("ambiguous axis and ratio witnesses required")
    return {
        "written": out,
        "read": 4,
        "witnesses": rows,
        "missing_axis_originals": len(same_ratio),
        "missing_ratio_originals": len(same_axis),
    }


def bits(count):
    return (count - 1).bit_length()


def layout(count, columns):
    # Fixed-length binary side information on this grid only. The common
    # column representation and the already available read are not counted.
    return {
        "columns": columns,
        "query_available_bits": 0,
        "one_shared_header_bits": bits(count),
        "separate_headers_bits": columns * bits(count),
        "joint_independent_header_bits": bits(count**columns),
        "direct_sign_bits": columns,
    }


def grid():
    queries = [
        q
        for q in product(QUERY_GRID, repeat=3)
        if sum(abs(v) == max(map(abs, q)) for v in q) == 1
    ]
    columns = list(product(COLUMN_GRID, repeat=3))
    headers = {header(q) for q in queries}
    seen = 0
    maximum = 0
    distinct_reads = 0
    for q in queries:
        meta = header(q)
        outputs = set()
        for p in columns:
            before = dot(q, p)
            for s in SIGNS:
                result = encode(p, s, meta)
                if dot(q, result) != before:
                    raise ArithmeticError("ordinary read changed")
                if decode(result, meta) != (p, s):
                    raise ArithmeticError("lost original")
                outputs.add(result)
                maximum = max(maximum, *(v.denominator for v in result))
                seen += 1
        if len(outputs) != 2 * len(columns):
            raise ArithmeticError("collision at fixed q")
        distinct_reads += len(outputs)
    return {
        "queries": len(queries),
        "columns": len(columns),
        "roundtrips": seen,
        "distinct_query_output_pairs": distinct_reads,
        "largest_denominator": maximum,
        "headers": len(headers),
        "axes": len({i for i, _ in headers}),
        "ratios": sorted({r for _, r in headers}),
    }


def study():
    witness = collisions()
    rows = grid()
    count = rows["headers"]
    if count != len(witness["witnesses"]):
        raise ArithmeticError("header bound is not tight")
    # Repeating a witness across columns suffices for the shared-query lower bound.
    # Choosing a witness independently in each column gives the product bound.
    return {
        "baseline": baseline(),
        "grid": rows,
        "omitted_header": witness,
        "query_grid": QUERY_GRID,
        "column_grid": COLUMN_GRID,
        "side_information": [layout(count, k) for k in (1, 2, 3, 4, 8)],
        "scope": "Exact rational coordinates, metadata bits only on the stated grid.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, default=str, separators=(",", ":"), allow_nan=False
        )
    )
