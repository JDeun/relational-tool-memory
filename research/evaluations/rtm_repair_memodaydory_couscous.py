"""COUSCOUS. One revision may reopen a previously settled count rectangle."""

import json
import sys
from collections import Counter
from pathlib import Path

import rtm_repair_memodaydory_semolina as s


def witness(g, lo, hi):
    i, j = lo
    x, y = hi
    for u in range(i, x + 1):
        for v in range(j, y + 1):
            if g[i][j] != g[u][v]:
                return [[i, j, g[i][j]], [u, v, g[u][v]]]
    raise ArithmeticError("rectangle is constant")


def audit(g, order):
    n = len(g) - 1
    same = s.detector(g)
    counts = Counter()
    sample = None
    for r, c, i, j, _ in s.terminals(g, order):
        counts["terminal"] += 1
        for di, dj, available in ((1, 0, r - i), (-1, 0, i), (0, 1, c - j), (0, -1, j)):
            if not available:
                continue
            counts["edits"] += 1
            a, b = i + di, j + dj
            x, y = a + n - r, b + n - c
            if same(a, b, x, y):
                counts["same" if g[i][j] == g[a][b] else "changed"] += 1
            else:
                counts["reopen"] += 1
                if sample is None:
                    sample = {
                        "observed": [r, c],
                        "matches": [i, j],
                        "old": g[i][j],
                        "delta": [di, dj],
                        "completions": witness(g, (a, b), (x, y)),
                    }
    return {"counts": counts, "example": sample}


if __name__ == "__main__":
    g = json.loads(Path(sys.argv[1]).read_text())["indices"]
    print(json.dumps({k: audit(g, k) for k in s.ORDERS}, sort_keys=True))
