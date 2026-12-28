"""Reports share a timeout, whose evidence must be replaced on receipt."""

import json
from fractions import Fraction as Q

# The pair arrives on time together or times out together. Tail bins describe report one.
M = ((1, 1, 3, 9, 6), (7, 7, 5, 0, 1))
MASK = {
    "timeout": (2, 3, 4),
    "late": (2, 3),
    "positive": (2,),
    "negative": (3,),
    "cancel": range(5),
}


def evidence(key):
    return [Q(sum(row[i] for i in MASK[key]), sum(row)) for row in M]


def combine(*keys):
    w = [Q(1), Q(1)]
    for key in keys:
        w = [p * x for p, x in zip(w, evidence(key), strict=True)]
    if sum(w) == 0:
        return None
    return w[0] / sum(w)


def study():
    path = [
        "cancel",
        "timeout",
        "positive",
        "late",
        "timeout",
        "negative",
        "cancel",
        "positive",
    ]
    vals = [combine(k) for k in path]
    assert vals[0] == vals[6] and vals[1] == vals[4] and vals[2] == vals[-1]
    return {
        "replay": vals,
        "wrong": combine("timeout", "positive"),
        "duplicate": combine("timeout", "timeout"),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
