"""GROAT. Distinguish count states by valid common sequences of unit edits."""

import json
import sys
from itertools import product
from pathlib import Path


def witness(rows, d, e):
    n = len(rows)
    lo = max(0, -e)
    hi = min(n, n - e)
    for i in range(n - d):
        if rows[i][lo:hi] != rows[i + d][lo + e : hi + e]:
            j = next(j for j in range(lo, hi) if rows[i][j] != rows[i + d][j + e])
            return i, j
    return None


def audit(rows):
    n = len(rows)
    if not n or any(len(row) != n for row in rows):
        raise ValueError("nonempty square grid required")
    checked = 0
    bad = []
    for d in range(n):
        for e in range(1 - n if d else 1, n):
            checked += 1
            hit = witness(rows, d, e)
            if hit is None:
                bad.append((d, e))
            else:
                i, j = hit
                if rows[i][j] == rows[i + d][j + e]:
                    raise ArithmeticError("invalid witness")
    # Ordered greedy independent set in the graph of indistinguishable pairs.
    # Excluding every bad displacement gives a certified distinguishable subset.
    selected = set()
    for i, j in product(range(n), repeat=2):
        if not any((i - d, j - e) in selected for d, e in bad):
            selected.add((i, j))
    return {
        "displacements": checked,
        "failed": bad,
        "subset": len(selected),
        "lower_bits": (len(selected) - 1).bit_length(),
        "upper_bits": (n * n - 1).bit_length(),
        "max_common_moves": 2 * (n - 1),
    }


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    if len({str(data["book"][k]) for k in data["used"]}) != len(data["used"]):
        raise ValueError("duplicate policy labels")
    print(json.dumps(audit(list(map(bytes, data["indices"]))), sort_keys=True))
