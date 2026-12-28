"""One channel versus three channels at equal number of device challenges."""

import json

import numpy as np
from rtm_repair_memodaydory_fogmartin import CELLS, OPTIONS, Q, distribution
from rtm_repair_memodaydory_redreed import keep, stop

SIZES = np.array([12, 48, 192, 768, 3072])
IDS = np.array([0, 1, 1, 0, 1])


def law(split):
    rows = []
    for j, spec in enumerate(OPTIONS):
        hist = [Q(0)] * 8
        for (z, a, b, c), v in zip(CELLS, distribution(*spec), strict=True):
            count = (
                3 * (a > 0) if (not split and j == 4) else sum(i > 0 for i in (a, b, c))
            )
            hist[count + 4 * (z == 1)] += v
        rows.append(hist)
    return np.array(rows, float)


def group(rng, split, n=32):
    p = law(split)
    increments = np.diff(np.r_[0, SIZES])
    result = []
    for j, s in enumerate(p):
        counts = np.stack(
            [rng.multinomial(m, s, size=n) for m in increments], 1
        ).cumsum(1)
        ok, top = keep(counts, p)
        a, cost = stop(ok, IDS, SIZES)
        result.append(
            [
                int((a == IDS[j]).sum()),
                int(((a >= 0) & (a != IDS[j])).sum()),
                int((a < 0).sum()),
                int(cost.sum()),
                int((IDS[top] == IDS[j]).sum()),
            ]
        )
    return result


def study(start):
    def trial(rng):
        return [group(rng, k) for k in (False, True)]

    return [trial(np.random.default_rng(i)) for i in range(start, start + 16)]


if __name__ == "__main__":
    print(json.dumps([study(i) for i in (56801001, 56901001)], sort_keys=True))
