"""Loss of access is different from a benefit of where a product is computed."""

import json
from itertools import product

SIGNS = (-1, 1)


def study():
    rows = list(product(SIGNS, repeat=3))
    best = max(
        sum(tab[2 * (a > 0) + (r > 0)] == b * r for a, b, r in rows)
        for tab in product(SIGNS, repeat=4)
    )
    written = sum((a + 2 * b * r) * b * r > 0 for a, b, r in rows)
    direct = sum((b * r) ** 2 == 1 for a, b, r in rows)
    count = 0

    def read(g, r):
        return [g[i] + 2 * g[4 + i] * r[i] for i in range(4)]

    for x in product(SIGNS, repeat=12):
        g, r = x[:8], x[8:]
        separate = tuple(a * b for a, b in zip(g[4:], r, strict=True))
        out = [g[i] + 2 * separate[i] for i in range(4)]
        assert out == read(g, r) and (g + separate)[:6] == x[:6]
        for j in range(4):
            new = read(g, r[:j] + (-r[j],) + r[j + 1 :])
            assert [(s * t < 0) for s, t in zip(out, new, strict=True)] == [
                i == j for i in range(4)
            ]
            count += 1
    return [best, written, direct, count]


if __name__ == "__main__":
    print(json.dumps(study()))
