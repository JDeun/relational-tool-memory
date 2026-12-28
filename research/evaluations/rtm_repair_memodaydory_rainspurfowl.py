"""Correct one exceptional setting, keep both the base relation and the exception."""

import json
from functools import lru_cache
from itertools import combinations, product


@lru_cache
def code(length):
    # Complementing a row across columns preserves all distances.
    for tail in combinations(
        [z for z in range(1, 1 << length) if z.bit_count() >= 3], 4
    ):
        cols = (0, *tail)
        if all((a ^ b).bit_count() >= 3 for a, b in combinations(cols, 2)):
            rows = tuple(
                sum(((c >> j) & 1) << i for i, c in enumerate(cols))
                for j in range(length)
            )
            return cols, rows
    return None


U = range(32)


def base(w, i):
    return sum(((i >> a) & 1) << j for j, a in enumerate(w))


def nearby(w):
    center = sum(1 << i for i in set(w))
    return (center, *(center ^ (1 << i) for i in range(5)))


def learn(read):
    cols, rows = code(6)
    seen = {}

    def ask(i):
        if i not in seen:
            seen[i] = int(read(i))
        return seen[i]

    w = []
    for j in range(3):
        v = sum(((ask(r) >> j) & 1) << k for k, r in enumerate(rows))
        cand = [i for i, c in enumerate(cols) if (v ^ c).bit_count() <= 1]
        if len(cand) != 1:
            return None
        w.append(cand[0])

    def exceptions():
        return {i: v for i, v in seen.items() if base(w, i) != v}

    area = nearby(w)
    if not exceptions():
        for r in area:
            if ask(r) != base(w, r):
                break
    e = exceptions()
    if len(e) > 1 or not e.keys() <= set(area):
        return None
    return tuple(w), e


def table(state):
    w, e = state
    return [e.get(i, base(w, i)) for i in U]


def study():
    sizes = [code(i) is not None for i in range(1, 7)]
    n = cost = peak = miss = 0
    for w in product(range(5), repeat=3):
        cases = [{}] + [{r: base(w, r) ^ v} for r in nearby(w) for v in range(1, 8)]
        for e in cases:
            log = set()

            def read(i, w=w, e=e, log=log):
                log.add(i)
                return e.get(i, base(w, i))

            pred = learn(read)
            assert pred == (w, e)
            if not e:
                for i in set(U) - log:
                    other = (w, {i: base(w, i) ^ 1})
                    assert learn(table(other).__getitem__) == pred
                    miss += 1
            n += 1
            cost += len(log)
            peak = max(peak, len(log))
    return {
        "exists": sizes,
        "code": code(6),
        "recovered": n,
        "read": cost,
        "max": peak,
        "indistinguishable": miss,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
