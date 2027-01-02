"""Physical probe panel for distinguishing a circuit change from a reporting change."""

import json
from itertools import combinations, product

WORLD = tuple(product((0, 1), repeat=4))
PANEL = (2, 0, 3, 8)


def read(h, i):
    w, d, r, s = h
    if i == 8:
        return s
    x, y = i >> 2, (i >> 1) & 1
    return (y if w else x) ^ ((i == 2) and not d) ^ r ^ s


def encode(h):
    return tuple(read(h, i) for i in PANEL)


def recover(bits):
    e, a, c, p = bits
    return c ^ a, 1 ^ e ^ c, a ^ p, p


def size(rows):
    return len({tuple(read(h, i) for i in rows) for h in WORLD})


def study():
    for h in WORLD:
        w, d, r, s = h
        assert recover(encode(h)) == h
        invisible = (w, d, 0, s ^ r)
        assert all(read(h, i) == read(invisible, i) for i in range(8))
    exact = [k for k in combinations(range(9), 4) if size(k) == 16]
    return {
        "normal": size(range(8)),
        "full": size(range(9)),
        "best_by_count": [
            max(size(c) for c in combinations(range(9), j)) for j in range(5)
        ],
        "panels": exact,
        "rows": [encode(h) for h in WORLD],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
