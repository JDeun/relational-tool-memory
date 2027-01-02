"""FIRECROWN. What remains invariant under a common change of scale?"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_honker import mass


def ratios(a, b):
    return [x / y for x, y in zip(b, a, strict=True)]


def profile(asymmetric):
    index = {
        z: mass(z, Q(5, 8), Q(1, 4), asymmetric) for z in product(range(8), repeat=3)
    }
    sizes = Counter()
    intact = 0
    for z, v in index.items():
        for i in range(8):
            if i == z[0]:
                continue
            f = ratios(v, index[i, z[1], z[2]])
            intact += int(len({x for r, x in enumerate(f) if r not in (i, z[0])}) == 1)
            sizes[max(Counter(f).values())] += 1
    return {
        "total": sum(sizes.values()),
        "sizes": dict(sizes),
        "untouched": intact,
        "example": ratios(index[0, 0, 0], index[1, 0, 0]),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {"equal": profile(False), "tilted": profile(True)},
            default=str,
            sort_keys=True,
        )
    )
