"""Exact reliability intervals for strict VANE gains under both regimes."""

import json
from fractions import Fraction as F
from math import comb

from rtm_repair_memodaydory_vane_bound import changes


def boundaries(n):
    table = []
    for k in range(n + 1):
        a = 27**k * 73 ** (n - k)
        b = 63**k * 37 ** (n - k)
        if a == b:
            continue
        threshold = F(1, 2) + F(5 * (a + b), 12 * abs(a - b))
        if threshold <= 1:
            table.append((threshold, int(a > b), a, b, comb(n, k)))
    return table


def lines(n, events, left, reverse):
    gains = [0, 0]
    saved = [0, 0]
    for start, cue, a, b, weight in events:
        if start > left:
            continue
        s, i = (b, a) if reverse else (a, b)
        slot = int(cue == reverse)
        gains[slot] += weight * (i - 11 * s)
        saved[slot] += weight * (37 * i + 73 * s)
    return [(F(a, 800 * 100**n), F(b - a, 800 * 100**n)) for a, b in (gains, saved)]


def solve(n=16):
    events = boundaries(n)
    cuts = sorted({F(1, 2), F(1), *(x[0] for x in events)})
    answer = []
    for j, left in enumerate(cuts):
        right = cuts[min(j + 1, len(cuts) - 1)]
        lower, upper = left, right
        lo_inc, hi_inc = True, left == 1
        for flip in (False, True):
            pair = lines(n, events, left, flip)
            for r in (left, (left + right) / 2):
                if tuple(a + b * r for a, b in pair) != changes(n, r, flip):
                    raise ArithmeticError("Incorrect change coefficients")
            for a, b in pair:
                if b == 0 and a <= 0:
                    upper = F(-1)
                if b > 0 and -a / b >= lower:
                    lower, lo_inc = -a / b, False
                if b < 0 and -a / b <= upper:
                    upper, hi_inc = -a / b, False
        if lower < upper or (lower == upper and lo_inc and hi_inc):
            if answer and answer[-1][1] == lower and (lo_inc or answer[-1][3]):
                lower, _, lo_inc, _ = answer.pop()
            answer.append((lower, upper, lo_inc, hi_inc))
    for lo, hi, a, b in answer:
        for r, test in ((lo, a), (hi, b), ((lo + hi) / 2, True)):
            if all(min(changes(n, r, f)) > 0 for f in (False, True)) != test:
                raise ArithmeticError("Endpoint mismatch")
    return {
        "n": n,
        "cuts": len(cuts),
        "intervals": [
            {"lo": str(lo), "hi": str(hi), "includeLo": a, "includeHi": b}
            for lo, hi, a, b in answer
        ],
    }


if __name__ == "__main__":
    print(json.dumps(solve(), sort_keys=True, indent=2))
