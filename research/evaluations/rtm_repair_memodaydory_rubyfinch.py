"""Stopping and abstention for three mechanisms with the same passive law."""

import json
from functools import lru_cache

import rtm_repair_memodaydory_newtonlark as a

Q = a.Q


@lru_cache(None)
def decide(w, n, cost):
    total = sum(w)
    good = a.best(w)
    stop = (
        (Q(good), Q(0), Q(total), Q(good))
        if 2 * good >= total
        else (Q(total, 2), Q(0), Q(0), Q(0))
    )
    choices = {"stop": stop}
    if n:
        for action in "PXY":
            terms = [decide(b, n - 1, cost)[1] for b in a.split(w, action)]
            score, qty, respond, hit = [
                (x + y) / 50 for x, y in zip(*terms, strict=True)
            ]
            choices[action] = (score - total * cost, qty + total, respond, hit)

    def rank(k):
        reward, count, rate, _ = choices[k]
        return reward, -count, rate

    k = max(choices, key=rank)
    return k, choices[k]


def policy(free, cost):
    states = a.split(a.INIT, "P") if free else [a.INIT]
    results = [decide(w, 4, cost) for w in states]
    total = sum(map(sum, states))
    score, count, resp, hit = [
        sum(v) / total for v in zip(*(r[1] for r in results), strict=True)
    ]
    assert score == hit + (1 - resp) / 2 - cost * count
    assert 0 <= hit <= resp <= 1 and 0 <= count <= 4 and score >= Q(1, 2)
    return {
        "first": [r[0] for r in results],
        "score": score,
        "count": count,
        "rate": resp,
        "hit": hit,
        "accuracy": hit / resp if resp else None,
    }


def study():
    return [
        [policy(free, cost) for cost in (Q(0), Q(1, 200), Q(1, 50), Q(1, 20))]
        for free in (False, True)
    ]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
