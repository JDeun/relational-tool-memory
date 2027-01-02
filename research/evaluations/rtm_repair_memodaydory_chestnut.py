"""CHESTNUT. Use only historical observations to lock the two-test decision tree."""

import json
import sys
from math import gcd
from pathlib import Path

import rtm_repair_memodaydory_almond as a

MODES = (
    "trust",
    "reset",
    "soft",
    "role",
    "bias",
    "wire",
    "soft_passive",
    "soft_gini",
    "wire_passive",
    "soft_map",
)


def reduce_weights(w):
    g = gcd(*w)
    if not g or min(w) < 0:
        raise ValueError("invalid masses")
    return tuple(j // g for j in w)


def archive(rows):
    w = (1,) * 8
    for x, y, e, s, d in rows:
        if d not in a.S:
            raise ValueError("invalid observation")
        w = a.children(w, (x, y, e, s))[int(d > 0)]
    return reduce_weights(w)


def transfer(w, mode):
    if mode not in MODES:
        raise ValueError("unknown mode")
    if mode == "trust":
        return w
    if mode == "reset":
        return (1,) * 8
    if mode.startswith("soft"):
        return reduce_weights([8 * x + sum(w) for x in w])
    mask = {"role": 4, "bias": 2, "wire": 1}[mode.split("_")[0]]
    return reduce_weights([x + w[i ^ mask] for i, x in enumerate(w)])


def tree(w, mode, n=2):
    if not n:
        post = reduce_weights(w)
        if mode == "soft_map":
            best = max(range(8), key=w.__getitem__)
            post = tuple(int(i == best) for i in range(8))
        return {"w": post, "policy": [a.answer(post, h)[0] for h in a.HIST]}
    rule = (
        "passive"
        if mode.endswith("passive")
        else "gini"
        if mode.endswith("gini")
        else "adaptive"
    )
    control, _ = a.plan(w, n, rule)
    return {
        "a": control,
        "children": [tree(child, mode, n - 1) for child in a.children(w, control)],
    }


def lock(record):
    w = archive(record["rows"])
    result = {"id": record["id"], "models": {k: tree(transfer(w, k), k) for k in MODES}}
    a.plan.cache_clear()
    a.final.cache_clear()
    return result


if __name__ == "__main__":
    records = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([lock(r) for r in records], sort_keys=True))
