"""Deferred observation and binary retention under an explicit linear cost."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_commonloon as c


def cost(p, price, b):
    now = 1 + b * price
    later = 256 * price + p
    assert (now > later) == (1 - p > (256 - b) * price)
    return (now, later)


def study():
    rows = [r for r in map(c.audit, c.U) if r["reads"] for _ in range(r["skip"])]
    n = len(rows)
    b = Q(sum(r["bits"] for r in rows), n)
    read = Q(sum(r["reads"] for r in rows), len(c.M) * n)
    trials = []
    for chance in (Q(1, 100), Q(1, 10), Q(1, 2), Q(1)):
        p = chance * read
        for price in (Q(0), Q(1, 1024), Q(1, 512), Q(1, 256), Q(1, 128)):
            now, later = cost(p, price, b)
            wins = sum(
                a > d
                for r in rows
                for a, d in [cost(chance * Q(r["reads"], len(c.M)), price, r["bits"])]
            )
            trials.append(
                {
                    "chance": str(chance),
                    "price": str(price),
                    "now": str(now),
                    "later": str(later),
                    "read": str(p),
                    "wins": wins,
                }
            )
    return {
        "cases": n,
        "bits": str(b),
        "raw": 256,
        "conditional": str(read),
        "trials": trials,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
