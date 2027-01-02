"""Second calibration selected by non-anticipating prefix recursion."""

import json
from functools import cache
from itertools import product

import rtm_repair_memodaydory_smallheron as f

STEPS = (3, 4, 5, 6)


def study():
    data = {}
    for log, block in f.logs():
        for u in f.S:
            data[u, log] = {j: f.score(block, 2, j, u) for j in STEPS}
            assert len({z[-1] for z in data[u, log].values()}) == 1

    @cache
    def stop(u, pre, j):
        if len(pre) == 6:
            return data[u, pre][j]
        return f.plus(stop(u, pre + (pair,), j) for pair in f.PAIRS)

    starts = list(product(f.S, product(f.PAIRS, repeat=3)))

    def fixed(j):
        return f.plus(stop(u, prefix, j) for u, prefix in starts)

    fixeds = [fixed(j) for j in STEPS]

    def compare(k):
        def best(u, pre):
            j = len(pre)
            now = stop(u, pre, j)
            if j < 6:
                later = f.plus(best(u, pre + (pair,)) for pair in f.PAIRS)
                if later[k] > now[k]:
                    return later
            return now + tuple(now[-1] * int(t == j) for t in STEPS)

        full = f.plus(best(u, pre) for u, pre in starts)
        actual = full[:6]
        clair = f.plus(
            max(rows.values(), key=lambda row: row[k]) for rows in data.values()
        )
        constant = max(fixeds, key=lambda v: v[k])
        assert constant[k] <= actual[k] <= clair[k] and sum(full[6:]) == f.DEN
        return {
            "key": f.KEYS[k],
            "fixed": f.summary(constant),
            "online": f.summary(actual),
            "clair": f.summary(clair),
            "freq": [f.Q(x, f.DEN) for x in full[6:]],
        }

    return [compare(k) for k in range(len(f.KEYS))]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
