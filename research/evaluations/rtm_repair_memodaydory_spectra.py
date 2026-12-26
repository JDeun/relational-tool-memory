"""SPECTRA. Capped rank-one writes, exact row reads and reversible state."""

import json
from fractions import Fraction as Q

SIZES = (2, 3, 4, 8, 16, 32)
HALF = Q(1, 2)
GRID = 8
BASE = GRID // 2 + 1


def rank(matrix):
    """Exact row elimination for a rectangular matrix."""
    rows = [list(map(Q, row)) for row in matrix]
    pivots = 0
    for j in range(len(rows[0])):
        idx = next((i for i in range(pivots, len(rows)) if rows[i][j]), None)
        if idx is None:
            continue
        rows[pivots], rows[idx] = rows[idx], rows[pivots]
        pivot = rows[pivots]
        for row in rows[pivots + 1 :]:
            if row[j]:
                factor = row[j] / pivot[j]
                for k in range(j, len(row)):
                    row[k] -= factor * pivot[k]
        pivots += 1
    return pivots


def write(state, u, v):
    return tuple(
        tuple(min(1, x + a * b) for x, b in zip(row, v, strict=True))
        for row, a in zip(state, u, strict=True)
    )


def difference(x, y):
    return tuple(
        tuple(a - b for a, b in zip(r, s, strict=True))
        for r, s in zip(x, y, strict=True)
    )


def read(state, q):
    return tuple(
        sum(w * x for w, x in zip(q, col, strict=True))
        for col in zip(*state, strict=True)
    )


def stream(state, u, v, q):
    """Accumulate q^T times the capped state without storing it."""
    out = [Q(0)] * len(v)
    for w, row, a in zip(q, state, u, strict=True):
        if w:
            for j, (x, b) in enumerate(zip(row, v, strict=True)):
                out[j] += w * min(1, x + a * b)
    return tuple(out)


def pack(state):
    """Write = +1/2 everywhere. Keep overflow in eighths for each output one."""
    code = 0
    for row in state:
        for x in row:
            t = GRID * x
            if not 0 <= t <= GRID or t != int(t):
                raise ValueError("state must lie on the eighths grid")
            if x >= HALF:
                code = BASE * code + int(t) - GRID // 2
    return code


def unpack(capped, code):
    """Read the saturated positions from the output, digits in reverse order."""
    rows = []
    for row in reversed(capped):
        values = []
        for y in reversed(row):
            overflow = 0
            if y == 1:
                code, overflow = divmod(code, BASE)
            values.append(y - HALF + Q(overflow, GRID))
        rows.append(tuple(reversed(values)))
    if code:
        raise ValueError("invalid side information")
    return tuple(reversed(rows))


def collisions(capped, u, v):
    # A nonunit output fixes the input uniquely. Each unit output allows
    # 4/8, 5/8, 6/8, 7/8 or 8/8 independently. This includes equality.
    m = sum(y == 1 for row in capped for y in row)
    count = BASE**m
    bits = (count - 1).bit_length()
    for code in (0, count - 1, sum((i % BASE) * BASE**i for i in range(m))):
        old = unpack(capped, code)
        if pack(old) != code or write(old, u, v) != capped:
            raise ArithmeticError("collision or digit order")
    return {"saturated": m, "preimages": count, "bits": bits}


def example(n):
    state = tuple(tuple(Q(1 if i == j else 3, 4) for j in range(n)) for i in range(n))
    u, v = (HALF,) * n, (1,) * n
    raw = tuple(tuple(x * y for y in v) for x in u)
    capped = write(state, u, v)
    delta = difference(capped, state)
    # Delta = (I + J)/4, with J all ones. Eigenvalues (n+1)/4 and 1/4.
    if any(
        4 * x != 1 + (i == j) for i, row in enumerate(delta) for j, x in enumerate(row)
    ):
        raise ArithmeticError("unexpected update")
    raw_rank, delta_rank = rank(raw), rank(delta)
    if (raw_rank, delta_rank) != (1, n):
        raise ArithmeticError("rank check")

    # The basis outputs are independent. No pair of fixed output vectors can
    # span all changes for n>2, even with arbitrary coefficients per query.
    basis = [tuple(int(i == j) for j in range(n)) for i in range(n)]
    queries = [*basis, (1,) * n, tuple((-1) ** i * (i + 1) for i in range(n))]
    for q in queries:
        if read(capped, q) != stream(state, u, v, q):
            raise ArithmeticError("row read")
    witness = None
    if n >= 3:
        w = (1, 1, -3) + (0,) * (n - 3)
        dots = tuple(
            sum(x * y for x, y in zip(row, w, strict=True)) for row in delta[:3]
        )
        if dots != (0, 0, -1):
            raise ArithmeticError("two-direction witness")
        witness = {"test_vector": w, "basis_change_dots": dots}

    naive = difference(capped, raw)
    lost = sum(x != 0 for row in difference(state, naive) for x in row)
    restored = unpack(capped, pack(state))
    if lost != n * (n - 1) or restored != state or write(restored, u, v) != capped:
        raise ArithmeticError("undo or redo")
    return {
        "n": n,
        "write_rank": raw_rank,
        "delta_rank": delta_rank,
        "two_suffice": delta_rank <= 2,
        "witness": witness,
        "equal_reads": len(queries),
        "naive_mismatches": lost,
        "undo_redo": True,
        "mixed": collisions(capped, u, v),
        "all_saturated": collisions(((1,) * n,) * n, u, v),
    }


def study():
    return {
        "study": "SPECTRA",
        "state": "Diagonal 1/4, off-diagonal 3/4. Add 1/2 to every entry, cap at 1. Delta = (I + ones)/4.",
        "reads": "All basis queries, ones and alternating signed magnitudes 1 through n. Rank limits fixed output spans for changes only.",
        "units": "Exact fixed-length side bits for undo given the capped output and the write, on inputs in {0,1/8,...,1}. Each saturated entry has five independent preimages. No runtime or RSS estimate.",
        "rows": [example(n) for n in SIZES],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
