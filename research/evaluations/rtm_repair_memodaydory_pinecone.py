"""PINECONE. Compress a terminal predictive mixture into four rational moments."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

import rtm_repair_memodaydory_almond as a


def moments(w):
    if len(w) != 8 or min(w) < 0 or not sum(w):
        raise ValueError("unknown belief")
    return tuple(
        F(sum(x * f(*h) for h, x in zip(a.HYPS, w, strict=True)), sum(w))
        for f in (
            lambda r, b, c: r,
            lambda r, b, c: b,
            lambda r, b, c: (1 - r) * c,
            lambda r, b, c: r * c,
        )
    )


def numerator(m, control):
    x, y, e, s = control
    q, b, c0, c1 = m
    t = x + (y - x) * q
    return 16 + 5 * t + 2 * b + 6 * e * (t if s == 1 else t - 2 * (x * c0 + y * c1))


def policy(m, h):
    p = [a.front(h, x, y) for x, y in a.PAIRS]
    base = [32 * w for w in p]
    stop = max(range(4), key=p.__getitem__)
    actions = [64 * base[stop]]
    answers = [stop]
    for sign in (1, -1):
        pos = [
            w * numerator(m, (x, y, h[0] * x, sign))
            for w, (x, y) in zip(p, a.PAIRS, strict=True)
        ]
        neg = [u - v for u, v in zip(base, pos, strict=True)]
        actions.append(64 * (max(neg) + max(pos)) - sum(base))
        answers.extend(max(range(4), key=r.__getitem__) for r in (neg, pos))
    return [a.ACTIONS[max(range(3), key=actions.__getitem__)], *answers]


def leaves(node):
    if "w" in node:
        yield node
    else:
        for child in node["children"]:
            yield from leaves(child)


def report(data):
    n = decisions = rates = 0
    distinct = set()
    actions = set()
    for record in data:
        for tree in record["models"].values():
            for leaf in leaves(tree):
                w = leaf["w"]
                m = moments(w)
                distinct.add(m)
                n += 1
                for control in a.CONTROL:
                    truth = F(sum(a.children(w, control)[1]), sum(w))
                    rates += int(numerator(m, control) != truth)
                pred = [policy(m, h) for h in a.HIST]
                actions.add(tuple(map(tuple, pred)))
                decisions += sum(
                    y != z for y, z in zip(pred, leaf["policy"], strict=True)
                )
    return {
        "leaves": n,
        "unique_moments": len(distinct),
        "unique_policies": len(actions),
        "rates": n * 16,
        "rate_errors": rates,
        "policies": 8 * n,
        "decision_errors": decisions,
    }


if __name__ == "__main__":
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text())), sort_keys=True))
