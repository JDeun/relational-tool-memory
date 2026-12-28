"""A finite continuation lower bound for exact action-only memories."""

import json
from itertools import product

import rtm_repair_memodaydory_gingergull as g


def count(pair, n=8, depth=4):
    tails = [x for m in range(depth + 1) for x in product((0, 1), repeat=m)]
    groups = [{} for _ in range(4)]
    answers = set()
    for x in product((0, 1), repeat=n):
        p, rate = g.mix(x, pair)
        sig = tuple(g.pick(g.mix(x + y, pair)[0]) for y in tails)
        answers.add(sig)
        direction = g.pick(p)
        for d, key in zip(
            groups, (direction, rate, (direction, rate), (sum(x), x[-1])), strict=True
        ):
            d.setdefault(key, set()).add(sig)
    return {
        "classes": len(answers),
        "bits": (len(answers) - 1).bit_length(),
        "collisions": [sum(len(s) > 1 for s in d.values()) for d in groups],
    }


def study():
    return [count(p) for p in g.PAIRS]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
