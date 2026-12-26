"""POLENTA. Byte-addressed exact direct rule table and signed count updates."""

import json
import sys
from itertools import product
from pathlib import Path
from struct import pack, unpack_from


def decision(a, ids):
    if (
        a not in (0, 1, 2)
        or len(ids) != 1 + int(a != 0)
        or any(y not in range(4) for y in ids)
    ):
        raise ValueError("invalid complete decision")
    return 16 * a + ids[0] + (4 * ids[1] if a else 0)


def decode(x):
    a = x >> 4
    return [a, [x % 4] if not a else [x % 4, (x >> 2) % 4]]


def compile_rows(rows):
    ids = {}
    index = bytes(ids.setdefault(tuple(row), len(ids)) for row in rows)
    segments = bytearray()
    offsets = bytearray()
    for row in ids:
        offsets.extend(pack("<H", len(segments)))
        for i, key in enumerate(row):
            if i == len(row) - 1 or key != row[i + 1]:
                segments.extend((i, key))
    offsets.extend(pack("<H", len(segments)))
    return index, bytes(offsets), bytes(segments)


def lookup(table, i, j):
    index, offsets, segments = table
    start, end = unpack_from("<HH", offsets, 2 * index[i])
    for pos in range(start, end, 2):
        if j <= segments[pos]:
            return segments[pos + 1], (pos - start) // 2 + 1
    raise ValueError("column out of range")


def audit(grid, reverse, book):
    n = len(grid)
    table = compile_rows(zip(*grid, strict=True) if reverse else grid)
    steps = updates = worst = 0

    def get(i, j):
        key, cost = lookup(table, j, i) if reverse else lookup(table, i, j)
        if key != grid[i][j]:
            raise ArithmeticError("lookup mismatch")
        return cost

    for i, j in product(range(n), repeat=2):
        cost = get(i, j)
        steps += cost
        worst = max(worst, cost)
        for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= x < n and 0 <= y < n:
                get(x, y)
                updates += 1
    storage = [len(part) for part in table]
    return {
        "counts_checked": n * n,
        "updates_checked": updates,
        "steps": steps,
        "worst_steps": worst,
        "row_offsets_segments_bytes": storage,
        "book_bytes": len(book),
        "shared_bytes": sum(storage) + len(book),
        "count_bytes": 2,
    }


def evaluate(data):
    book = bytes(decision(*d) for row in data["book"] for d in row)
    if any(
        len(row) != 64 or any(decode(book[i * 64 + j]) != d for j, d in enumerate(row))
        for i, row in enumerate(data["book"])
    ):
        raise ArithmeticError("decision mismatch")
    return {
        k: audit(data["indices"], v, book)
        for k, v in (("role_first", False), ("wire_first", True))
    }


if __name__ == "__main__":
    print(
        json.dumps(evaluate(json.loads(Path(sys.argv[1]).read_text())), sort_keys=True)
    )
