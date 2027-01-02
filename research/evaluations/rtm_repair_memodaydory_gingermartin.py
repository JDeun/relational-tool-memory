"""First-passage probabilities of a sequential policy comparison under fair logging."""

import json
from fractions import Fraction as Q


def crossing(a, b, n=128):
    # Numerators out of 20 for incumbent success, candidate success, or neither.
    left = {(0, 0): 1}
    total = 1
    spend = 0
    out = []
    for j in range(1, n + 1):
        spend = 20 * (spend + sum(left.values()))
        nxt = {}
        for (x, y), v in left.items():
            for u, w, p in ((x, y, 20 - a - b), (x + 1, y, b), (x, y + 1, a)):
                if 3**u >= 20 * 2 ** (u + w):
                    continue
                nxt[u, w] = nxt.get((u, w), 0) + v * p
        left = nxt
        total *= 20
        if j in (16, 64, n):
            prob = 1 - Q(sum(left.values()), total)
            if b <= a:
                assert prob <= Q(1, 20)
            out.append([str(prob), str(Q(spend, total))])
    return out


def study():
    return [crossing(a, b) for a, b in ((6, 6), (7, 4), (4, 7), (2, 8))]


if __name__ == "__main__":
    print(json.dumps(study()))
