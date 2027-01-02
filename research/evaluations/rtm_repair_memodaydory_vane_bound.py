"""Closed-form changes from cancelling calls when three reports agree.

This audit uses two binomial probabilities and a single rational threshold.
It needs no joint table or hidden report arrays.
"""

from fractions import Fraction as F
from math import comb


def changes(n, r, flipped=False, blind=False):
    if type(n) is not int or n < 0 or type(r) not in (int, F) or not 0 <= r <= 1:
        raise ValueError("Expected a nonnegative integer and exact reliability")
    hits = saved = F(0)
    for k in range(n + 1):
        shared = F(comb(n, k) * 27**k * 73 ** (n - k), 2 * 100**n)
        independent = F(comb(n, k) * 63**k * 37 ** (n - k), 2 * 100**n)
        p = independent / (shared + independent)
        if flipped:
            shared, independent = independent, shared
        assumed = 1 if blind else r
        q = assumed * p + (1 - assumed) * (1 - p)
        for cue, belief in enumerate((q, 1 - q)):
            if belief < F(11, 12):
                continue
            weight = r if cue == flipped else (1 - r)
            hits += weight * (independent - 11 * shared) / 400
            saved += weight * (37 * independent + 73 * shared) / 400
    return hits, saved


def verify():
    from rtm_repair_memodaydory_vane import RATES, N, buoy, exact

    count = 0
    for r in RATES:
        for flipped in (False, True):
            scores = [exact(delta, N, r, flipped) for delta in buoy.DELTAS]
            for name in ("conservative", "blind"):
                hits = (
                    sum(s[name]["accuracy"] - s["reset"]["accuracy"] for s in scores)
                    / 4
                )
                saved = sum(s["reset"]["calls"] - s[name]["calls"] for s in scores) / 4
                if (hits, saved) != changes(N, r, flipped, name == "blind"):
                    raise ArithmeticError(
                        "Cancellations do not agree with the closed form"
                    )
                count += 1
    return count


if __name__ == "__main__":
    print(verify())
