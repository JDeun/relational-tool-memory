"""Question-independent instrumentation for circuits with at most two interaction gates."""

import json
from collections import defaultdict
from itertools import combinations

from rtm_repair_memodaydory_goldenwhin import task


def incidence(n, form):
    a, b = form
    return (int(a != 0) + int(b != 0), a & b, a ^ b)


def degree(form):
    return tuple(sorted(v.bit_count() for v in form if v))


def recover(n, items):
    # All splits consistent with membership counts; no access to a query.
    _, _shared, single = incidence(n, items[0])
    if len(items) == 1:
        return 0
    pivot = single & -single
    cuts = [1 << i for i in range(n) if (1 << i) & single and (1 << i) != pivot]

    def depth(rows, t):
        if len(rows) == 1:
            return t
        split = [[], []]
        for form in rows:
            gate = next(k for k in form if k & pivot)
            split[int(bool(cuts[t] & gate))].append(form)
        return max(depth(q, t + 1) for q in split if q)

    bound = (len(items) - 1).bit_length()
    cost = depth(items, 0)
    assert cost >= bound
    return cost


def study():
    out = []
    for n in range(5, 9):
        groups = defaultdict(list)
        benchmark = []
        for s in range(3):
            data = task(n, s)
            if not s:
                for block in data.values():
                    for form, *_ in block:
                        groups[incidence(n, form)].append(form)
            row = []
            for probe in (
                lambda v: len(degree(v)),
                degree,
                lambda v, n=n: incidence(n, v),
            ):
                pairs = wrong = 0
                for block in data.values():
                    for a, b in combinations(block, 2):
                        if probe(a[0]) == probe(b[0]):
                            pairs += 1
                            wrong += int(a[2] != b[2])
                row.append([pairs, wrong])
            benchmark.append(row)
        cost = max(recover(n, v) for v in groups.values())
        size = max(map(len, groups.values()))
        out.append(
            {
                "n": n,
                "remaining": benchmark,
                "largest": size,
                "cost": cost,
                "lower": (size - 1).bit_length(),
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
