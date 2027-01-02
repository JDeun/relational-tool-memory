"""Single-fault interventions infer the wiring before conditional reads."""

import json
import random
from collections import Counter
from functools import lru_cache
from itertools import permutations

import rtm_repair_memodaydory_greywarbler as g

P = list(permutations(g.A))


def fit(rng, w, n):
    x = [
        [sum((rng.randrange(5) != 0) == (c == w[j]) for _ in range(n)) for c in g.A]
        for j in g.A
    ]
    return max(P, key=lambda p: sum(x[j][p[j]] for j in g.A))


@lru_cache
def value(w, p):
    a, b = (w[p.index(k)] for k in (0, 1))
    neg, pos = g.fork(g.PRIOR, a, g.R)
    no, yes = g.fork(neg, b, g.R)
    joint = pos[0] + yes[1] + no[2]
    single = (1 + 2 * joint) / 3
    # The direct conditional rule performs the same two lookups without any layer.
    return single, joint, 1 + sum(neg)


def one(seed):
    rng = random.Random(seed)
    out = {}
    for n in (1, 3, 9):
        cnt = Counter((w, fit(rng, w, n)) for w in P for _ in range(512))
        vals = [
            sum(v * value(w, p)[k] for (w, p), v in cnt.items()) / cnt.total()
            for k in range(3)
        ]
        out[n] = {
            "correct": sum(cnt[w, w] for w in P),
            "trials": cnt.total(),
            "expected": list(map(str, vals)),
        }
    return out


if __name__ == "__main__":
    print(json.dumps([one(52201001), one(52301001)], sort_keys=True))
