"""R9501. Eight reads of ordinary targets or immutable known-answer controls."""

from fractions import Fraction as F
from functools import cache

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "8222aad03eaf2058a4351c14ea00ee5a350b1c05"
NAMES = ("theory", "data", "measure", "score", "verify", "transfer")
ARMS = ("adaptive", "fixed", "fresh")
SCENARIOS = ("matched", "uninformative", "swapped")
FIRST = (0, 0, 0, 0)
REGIMES = ((F(1, 32), F(12, 32)), (F(12, 32), F(1, 32)))


def file(n, label):
    if n not in range(9501, 9507) or label != NAMES[n - 9501]:
        raise ValueError("Unexpected known-answer stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayknown-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9501]), PINS[n])


@cache
def belief(c, e):
    """Only known-answer replies change the relative regime weights."""
    if not 0 <= e <= c <= 8:
        raise ValueError("Invalid anchor counts")
    mass = [err**e * (1 - err) ** (c - e) for _, err in REGIMES]
    w = [v / sum(mass) for v in mass]
    change = sum(p * q for p, (q, _) in zip(w, REGIMES, strict=True))
    error = sum(p * r for p, (_, r) in zip(w, REGIMES, strict=True))
    joint = REGIMES[0][0] * REGIMES[0][1]
    conflict = change + error - 2 * joint
    # Probabilities of change for an unseen, agreeing and conflicting target.
    return (
        (change, joint / (1 - conflict), (change - joint) / conflict),
        conflict,
        error,
    )


def advance(state, reference, bit):
    t, d, c, e = state
    if reference:
        return (t, d, c + 1, e + bit)
    return (t + 1, d + bit, c, e)


@cache
def solve(state, fixed=-1):
    t, d, c, e = state
    if not (0 <= d <= t and 0 <= e <= c and t + c <= 8 and -1 <= fixed <= 8):
        raise ValueError("Invalid observations")
    probs, conflict, error = belief(c, e)
    if t + c == 8:
        return sum(
            n * max(p, 1 - p) for n, p in zip((32 - t, t - d, d), probs, strict=True)
        ), -1
    actions = (0, 1) if fixed == -1 else (int(c < fixed),)
    winner = (F(-1), -1)
    for ref in actions:
        chance = error if ref else conflict
        value = sum(
            q * solve(advance(state, ref, bit), fixed)[0]
            for bit, q in enumerate((1 - chance, chance))
        )
        if value > winner[0]:
            winner = (value, ref)
    return winner


def report():
    exact = [solve(FIRST, k)[0] for k in (*range(9), -1)]
    best = max(range(9), key=exact.__getitem__)
    return {
        "run": 9501,
        "registration": REG,
        "sources": [],
        "layout": "Expected correct targets under matched errors, fixed known-answer counts zero to eight then adaptive. Exact fractions and best fixed count. Target on ties.",
    }, {
        "values": np.array(list(map(float, exact))),
        "exact": np.array(list(map(str, exact))),
        "best": np.array(best),
    }


if __name__ == "__main__":
    io.save(file(9501, "theory"), *report())
