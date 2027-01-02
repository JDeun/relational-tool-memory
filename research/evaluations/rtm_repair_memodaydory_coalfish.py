"""COALFISH. Sign of an RMS-normalized, projected one-coordinate change.

The sign checks use rational arithmetic even with irrational square roots.
All floating-point calculations are confined to explicit rounding examples.
"""

import json
import math
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product


def sign(x):
    return (x > 0) - (x < 0)


def dot(u, v):
    return sum((x * y for x, y in zip(u, v, strict=True)), F())


def extract(matrix, j):
    """Solve P^T u=e_j over Q. Set any free output weights to zero."""
    columns = tuple(zip(*matrix, strict=True))
    if not 0 <= j < len(columns):
        raise ValueError("bad coordinate")
    rows = [[F(v) for v in column] + [F(i == j)] for i, column in enumerate(columns)]
    pivots = []
    for i in range(len(matrix)):
        r = len(pivots)
        idx = next((k for k in range(r, len(rows)) if rows[k][i]), None)
        if idx is None:
            continue
        rows[r], rows[idx] = rows[idx], rows[r]
        d = rows[r][i]
        rows[r] = [v / d for v in rows[r]]
        for k, row in enumerate(rows):
            if k != r and row[i]:
                rows[k] = [a - row[i] * b for a, b in zip(row, rows[r], strict=True)]
        pivots.append(i)
    if any(not any(row[:-1]) and row[-1] for row in rows):
        return None
    result = [F(0)] * len(matrix)
    for r, i in enumerate(pivots):
        result[i] = rows[r][-1]
    return tuple(result)


def determinant(matrix):
    if not matrix:
        return 1
    return sum(
        (-1) ** j * v * determinant([row[:j] + row[j + 1 :] for row in matrix[1:]])
        for j, v in enumerate(matrix[0])
    )


def rank(matrix):
    """Independent rank check by minors on small rational matrices."""
    m, n = len(matrix), len(matrix[0])
    for size in range(min(m, n), 0, -1):
        for ii in combinations(range(m), size):
            for jj in combinations(range(n), size):
                if determinant([[matrix[i][j] for j in jj] for i in ii]):
                    return size
    return 0


def radical(a, p, b, q):
    """Exact sign of a/sqrt(p) - b/sqrt(q)."""
    if p <= 0 or q <= 0:
        raise ValueError("undefined normalization")
    sa, sb = sign(a), sign(b)
    if sa != sb:
        return sign(sa - sb)
    return sa * sign(a * a * q - b * b * p)


def difference(after, before, drift=0):
    """Exact sign after adding a rational residual difference."""
    a, p = map(F, after)
    b, q = map(F, before)
    r = F(drift)
    s = radical(a, p, b, q)
    if not s:
        return sign(r)
    if not r or s == sign(r):
        return s
    # Compare squared magnitudes only after checking that the signs oppose.
    return s * radical(a * a / p + b * b / q - r * r, 1, 2 * a * b, p * q)


def output(matrix, u, v, epsilon):
    """One RMS group, with fixed gain folded into the output columns."""
    if epsilon < 0 or not v:
        raise ValueError("invalid normalization")
    norm = F(epsilon) + dot(v, v) / len(v)
    if norm == 0:
        raise ValueError("undefined zero RMS")
    projected = tuple(dot(row, v) for row in matrix)
    return dot(u, projected), norm


def shifted(v, j, h):
    return tuple(x + h if i == j else x for i, x in enumerate(v))


def reduced(matrix, u, v, j, h, epsilon):
    """Direct scalar extraction of the same projected difference."""
    w = tuple(dot(u, col) for col in zip(*matrix, strict=True))
    c = len(v) * F(epsilon) + sum(F(z) ** 2 for i, z in enumerate(v) if i != j)
    offset = dot(v, w) - v[j] * w[j]

    def value(t):
        return w[j] * t + offset, (t * t + c) / len(v)

    return value(v[j] + h), value(v[j]), w[j], offset, c


def isolated_sign(v, j, h, epsilon):
    """Apply the monotonicity result, including the zero-stabilizer edge."""
    if epsilon < 0:
        raise ValueError("negative stabilizer")
    if epsilon > 0 or any(z for i, z in enumerate(v) if i != j):
        return sign(h)
    if v[j] == 0 or v[j] + h == 0:
        raise ValueError("undefined zero RMS")
    return sign(sign(v[j] + h) - sign(v[j]))


def margin_squared(d, x, h, c, weight=1):
    """Square of a lower bound on |change| for an isolated coordinate."""
    if d < 1 or c <= 0:
        raise ValueError("strict monotonicity required")
    return d * F(weight * h * c) ** 2 / (F(max(x * x, (x + h) ** 2)) + c) ** 3


def exact(pair):
    value, norm = map(F, pair)
    a, b = math.isqrt(norm.numerator), math.isqrt(norm.denominator)
    if a * a != norm.numerator or b * b != norm.denominator or not a:
        raise ValueError("not a positive rational square")
    return value * F(b, a)


def examples():
    matrix = ((1, 3), (0, 1))
    v = (0, 1)
    eps = F(1, 2)

    def delta(u, h):
        return exact(output(matrix, u, shifted(v, 0, h), eps)) - exact(
            output(matrix, u, v, eps)
        )

    pure = extract(matrix, 0)
    clean = delta(pure, 4)
    mixed = delta((1, 0), 4)
    erased = delta((1, -1), 4)
    drift = clean - 2
    reversed_gate = delta(pure, -4)
    if (clean, mixed, erased, drift, reversed_gate) != (
        F(4, 3),
        F(-2, 3),
        0,
        F(-2, 3),
        F(-4, 3),
    ):
        raise ArithmeticError("rational witness failed")
    if delta(pure, 0) != 0 or extract(((1, 3), (2, 6)), 0) is not None:
        raise ArithmeticError("loss of identifiability missed")
    flat = difference(output(((1,),), (1,), (2,), 0), output(((1,),), (1,), (1,), 0))
    if flat != 0:
        raise ArithmeticError("flat ray changed")
    return {
        "P": matrix,
        "coordinate": 0,
        "readout": list(map(str, pure)),
        "v": v,
        "epsilon": str(eps),
        "score": 4,
        "pure": str(clean),
        "column_as_reader": str(mixed),
        "mixed_1_2": str(erased),
        "common_residual_5": str((clean + 5) - 5),
        "uncancelled_minus_2": str(drift),
        "gate_negative": str(reversed_gate),
        "precompensated_negative": str(delta(pure, (-1) * (-4))),
        "gate_zero": str(delta(pure, 0)),
        "zero_epsilon_1_to_2_dimension_1": flat,
        "dependent_columns": ((1, 3), (2, 6)),
        "partial_rank_reader": list(map(str, extract(((1, 1, 2), (0, 1, 2)), 0))),
    }


def rounding():
    """Two mathematically positive changes collapse at different FP64 stages."""
    records = []
    for x, h in ((1, F(1, 2**54)), (2**27, 2**27)):

        def norm(t):
            return t / math.sqrt(t * t + 1.0)

        before, after = float(x), float(x) + float(h)
        real = difference(
            output(((1,),), (1,), (x + h,), 1), output(((1,),), (1,), (x,), 1)
        )
        if real != 1 or norm(before) != norm(after):
            raise ArithmeticError("expected binary64 collapse")
        records.append(
            {
                "x": x,
                "h": str(h),
                "d": 1,
                "epsilon": 1,
                "exact_sign": real,
                "input_tied": before == after,
                "before": norm(before),
                "after": norm(after),
            }
        )
    return records


def matrix_audit():
    counts = Counter()
    for cells in product((-1, 0, 1), repeat=6):
        matrix = (cells[:3], cells[3:])
        full = rank(matrix)
        for j in range(3):
            reader = extract(matrix, j)
            deleted = tuple(row[:j] + row[j + 1 :] for row in matrix)
            if (reader is not None) != (rank(deleted) < full):
                raise ArithmeticError("rank criterion mismatch")
            if reader is not None and tuple(
                dot(reader, col) for col in zip(*matrix, strict=True)
            ) != tuple(int(i == j) for i in range(3)):
                raise ArithmeticError("bad extraction")
            counts["possible" if reader is not None else "impossible"] += 1
    return dict(counts)


def grid():
    matrix = ((2, 1, 0), (0, 1, 1), (1, 0, 1))
    counts = Counter()
    for j in range(3):
        u = extract(matrix, j)
        for v, g, score, eps in product(
            product((-1, 0, 1), repeat=3),
            (-2, F(-1, 2), 0, F(1, 2), 2),
            (-3, -1, 0, 1, 3),
            (0, F(1, 2)),
        ):
            h = g * score
            candidate = shifted(v, j, h)
            if eps == 0 and (not any(v) or not any(candidate)):
                counts["undefined"] += 1
                continue
            old, new = output(matrix, u, v, eps), output(matrix, u, candidate, eps)
            right, left, weight, offset, c = reduced(matrix, u, v, j, h, eps)
            if (new, old) != (right, left) or (weight, offset) != (1, 0):
                raise ArithmeticError("direct contraction mismatch")
            result = difference(new, old)
            if result != isolated_sign(v, j, h, eps):
                raise ArithmeticError("monotonicity mismatch")
            counts["defined"] += 1
            if c == 0:
                counts["flat_or_crossing"] += 1
                counts["flat_nonzero"] += int(h != 0 and not result)
            elif not g:
                counts["zero_gate_nonzero_score"] += int(score != 0 and not result)
            else:
                if result * sign(g) != sign(score):
                    raise ArithmeticError("post-read correction failed")
                pre = difference(
                    output(matrix, u, shifted(v, j, abs(g) * score), eps), old
                )
                if pre != sign(score):
                    raise ArithmeticError("precompensation failed")
                counts["compensated"] += 1
                counts["raw_wrong"] += int(result != sign(score))
                if h:
                    # Difference squared minus the monotonicity bound.
                    a, p = new
                    b, q = old
                    lower = margin_squared(len(v), v[j], h, c)
                    if radical(a * a / p + b * b / q - lower, 1, 2 * a * b, p * q) < 0:
                        raise ArithmeticError("margin bound failed")
                    counts["margin"] += 1
    return dict(counts)


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "rank": matrix_audit(),
                "counts": grid(),
                "examples": examples(),
                "binary64": rounding(),
                "proof": {
                    "projection": "The fixed output gain is included in P. An isolated reader has transpose(P)u=e_j. It exists exactly when column j lies outside the span of the other columns. Necessity follows by applying u to that span. For sufficiency take the nonzero orthogonal component of column j and rescale it.",
                    "derivative": "Set x=v_j, h=g*s, w=transpose(P)u, A=sum_{i!=j} w_i v_i and C=d*epsilon+sum_{i!=j} v_i^2. The scalar read is sqrt(d)*(w_j*x+A)/sqrt(x^2+C). Its derivative is sqrt(d)*(w_j*C-A*x)/(x^2+C)^(3/2). For A=0,C>0,w_j!=0 the difference has sign w_j*g*s.",
                    "mixing": "Over a bounded interval it suffices that the affine derivative numerator retains the desired strict sign at both endpoints. For uniform recovery by a fixed signed difference on unrestricted vectors, nonzero nuisance weights allow A!=0, and then the derivative changes sign as x varies. A zero selected coefficient cannot identify the change when the other entries are zero.",
                    "gate": "Known nonzero gate signs can be corrected after reading or multiplied into s before writing. Without a gate sign, (g,s) and (-g,-s) produce the same input. With epsilon zero and C=0, normalization is constant along either open ray and undefined at zero.",
                    "margin": "With A=0 and C>0, the absolute change is at least sqrt(d)*abs(w_j*h)*C/(C+max(x^2,(x+h)^2))^(3/2). An unchanged residual cancels. A smaller absolute additive error than this bound preserves a nonzero sign. There is no uniform positive margin.",
                    "scope": "A direct path with the same gate and score can use sign(w_j*g*s) or the two scalar reads when normalization, projection and residual assumptions hold. This does not establish equality of altered downstream caches or immunity to subsequent nonlinearities.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
