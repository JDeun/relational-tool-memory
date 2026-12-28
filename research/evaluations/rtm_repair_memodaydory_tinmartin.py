"""Information about the cause versus future decision utility."""

import json
from collections import Counter
from fractions import Fraction as Q
from math import log2


def trial(action):
    counts = [Counter(), Counter()]
    for h, w in zip("MTC", (2, 1, 1), strict=True):
        for b in (0, 1):
            test = (0, h != "M", h == "C", 0)[action]
            out = (b ^ (h == "C"), b)
            counts[test][out] += w
    p = [Q(v.total(), 8) for v in counts if v]
    return {
        "information": -sum(float(k) * log2(k) for k in p),
        "pair": str(Q(sum(max(v.values(), default=0) for v in counts), 8)),
        "answers": [len(v) for v in counts if v],
    }


def study():
    return {
        name: trial(i) for i, name in enumerate(("none", "archive", "now", "other"))
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
