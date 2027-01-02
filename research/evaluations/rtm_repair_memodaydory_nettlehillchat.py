"""Reduce the radius with per-name norms before executing the omitted direction."""

import json

import rtm_repair_memodaydory_chalkdawnrobin as signed
import rtm_repair_memodaydory_cloudhillauk as m
from rtm_repair_memodaydory_cloudhillauk import a, d

SEEDS = range(192701001, 192701005)


def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
    args = seed, k, trained, w, v, coef, act, y, S, pred, ctx, req
    broad = signed.inspect(*args)["signed"]
    summary = signed.inspect(*args, tight=True)
    assert all(x <= y for x, y in zip(broad[:2], summary["signed"][:2]))
    summary["broad"] = broad[:2]
    return summary


def trial(seed, k, trained, n=256):
    return m.trial(seed, k, trained, n, diagnostic=inspect)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
