"""Exact stopped detection and a nonexchangeable null stress test."""

import json

from rtm_repair_memodaydory_sandstarling import LEVEL, Q, alarm, comb, path, paths, plan


def power(q, k, n):
    return q**k * (1 - q) ** (n - k)


def evaluate(tau, q, c):
    early = det = miss = delay = Q(0)
    for k, y, p in paths():
        wt = (
            comb(12, k)
            * power(LEVEL, k + sum(y[: tau - 1]), 11 + tau)
            * power(q, sum(y[tau - 1 :]), 9 - tau)
        )
        t = alarm(p, c)
        if t < tau:
            early += wt
        else:
            if t <= 8:
                det += wt
            else:
                miss += wt
            delay += wt * (t - tau + 1)
    assert early + det + miss == 1
    return list(map(str, (early, det, miss, delay / (1 - early))))


def corrupt(q, c):
    # Three independent blocks of four historic copies and two future blocks.
    return sum(
        comb(3, k) * power(q, k, 3) * power(q, a + b, 2)
        for k in range(4)
        for a in range(2)
        for b in range(2)
        if alarm(path(4 * k, (a,) * 4 + (b,) * 4), c) <= 8
    )


def study():
    out = {"shortcut": str((1 - LEVEL) ** 12 * (1 - (1 - LEVEL) ** 8))}
    for key, c in plan().items():
        if key == "next":
            continue
        out[key] = {
            "steady": evaluate(1, LEVEL, c),
            "copied": str(corrupt(LEVEL, c)),
            "shift": [
                [evaluate(t, q, c) for t in (1, 4, 7)] for q in (Q(1, 2), Q(9, 10))
            ],
        }
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
