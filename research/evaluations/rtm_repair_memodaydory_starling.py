"""STARLING. Two unlabeled report mixtures and exact calibration designs."""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, isqrt, lcm

WORLDS = (
    (Q(3, 4), Q(5, 8), Q(7, 8)),
    (Q(1, 4), Q(7, 8), Q(5, 8)),
)
BUDGET = 12
HISTORY = 5
SIGNALS = tuple(product((-1, 1), repeat=2))


def word(env, n, k):
    """Joint mass of hidden channel and a particular ordered report word."""
    pi, u, v = env
    return pi * u**k * (1 - u) ** (n - k), (1 - pi) * (1 - v) ** k * v ** (n - k)


def moments(env):
    return tuple(sum(word(env, i, i)) for i in (1, 2, 3))


def recover(values):
    """Recover ordered atoms from exact moments of a rational two-atom law."""
    a, b, c = values
    var = b - a * a
    if var <= 0:
        raise ValueError("two atoms of positive mass required")
    root_sum = (c - a * b) / var
    root_product = root_sum * a - b
    disc = root_sum**2 - 4 * root_product
    if disc <= 0:
        raise ValueError("two distinct real roots required")
    gap = Q(isqrt(disc.numerator), isqrt(disc.denominator))
    if gap * gap != disc:
        raise ValueError("this exact reconstruction expects rational rates")
    low, high = (root_sum - gap) / 2, (root_sum + gap) / 2
    pi = (a - low) / gap
    if not (0 <= low < Q(1, 2) < high <= 1 and 0 < pi < 1):
        raise ValueError("invalid ordering or mixing probability")
    return pi, high, 1 - low


def identify(env):
    m = moments(env)
    recovered = recover(m)
    if recovered != env:
        raise ArithmeticError("moment recovery failed")
    ordered = {
        "".join(bits): sum(word(env, n, bits.count("A")))
        for n in (1, 2)
        for bits in product("AB", repeat=n)
    }
    joint = [word(env, HISTORY, k) for k in range(HISTORY + 1)]
    return {
        "pi_u_v": env,
        "moments": m,
        "recovered": recovered,
        "ordered": ordered,
        "posterior_A": [a / (a + b) for a, b in joint],
        "choice": "".join("A" if a >= b else "B" for a, b in joint),
    }


def partitions(total, cap=None):
    if not total:
        yield ()
        return
    cap = total if cap is None else min(total, cap)
    for first in range(cap, 0, -1):
        for rest in partitions(total - first, first):
            yield (first, *rest)


@cache
def counts(worlds, n):
    """Convert binomial joint probabilities to integers with a common unit."""
    rows = [
        tuple(tuple(comb(n, k) * x for x in word(env, n, k)) for env in worlds)
        for k in range(n + 1)
    ]
    unit = lcm(*(x.denominator for row in rows for pair in row for x in pair))
    integers = tuple(
        tuple(tuple(int(x * unit) for x in pair) for pair in row) for row in rows
    )
    if any(sum(sum(row[i]) for row in integers) != unit for i in range(2)):
        raise ArithmeticError("invalid report distribution")
    return unit, integers


def calibration(worlds, design):
    # Equal likelihood pairs share a posterior. Keep multiplicities so that
    # different tools with the same number of reports are still independent.
    dist = Counter({(1, 1): 1})
    unit = 1
    for n in design:
        den, rows = counts(worlds, n)
        following = Counter()
        for (left, right), copies in dist.items():
            for a, b in rows:
                following[left * sum(a), right * sum(b)] += copies
        dist = following
        unit *= den
    if any(sum(key[i] * m for key, m in dist.items()) != unit for i in range(2)):
        raise ArithmeticError("incomplete calibration law")
    return unit, dist


def signal_hits(action, hidden):
    return sum(pair[action] == pair[hidden] for pair in SIGNALS)


def evaluate(worlds, design):
    unit, dist = calibration(worlds, design)
    den, fresh = counts(worlds, HISTORY)
    names = ("mixture", "commit", "majority", "oracle")
    hits = dict.fromkeys(names, 0)
    identified = correct_channel = 0
    scores = tuple(
        tuple(signal_hits(action, hidden) for hidden in range(2)) for action in range(2)
    )
    for (left, right), copies in dist.items():
        identified += max(left, right) * copies
        inferred = int(right > left)
        for k, row in enumerate(fresh):
            a = left * row[0][0] + right * row[1][0]
            b = left * row[0][1] + right * row[1][1]
            correct_channel += copies * max(a, b)
            # Conditioning on the new tool updates the world probabilities
            # again. Only the committed decision freezes its world in advance.
            choices = (
                int(b > a),
                int(row[inferred][1] > row[inferred][0]),
                int(2 * k < HISTORY),
            )
            for method, action in zip(names[:3], choices, strict=True):
                w, z = scores[action]
                hits[method] += copies * (w * a + z * b)
            for mass, (x, y) in zip((left, right), row, strict=True):
                w, z = scores[int(y > x)]
                hits["oracle"] += copies * mass * (w * x + z * y)
    total = 2 * unit * den
    rates = {k: Q(v, total * len(SIGNALS)) for k, v in hits.items()}
    if not (
        rates["oracle"] >= rates["mixture"] >= max(rates["commit"], rates["majority"])
        and rates["mixture"] == (1 + Q(correct_channel, total)) / 2
    ):
        raise ArithmeticError("decision envelope or signal weighting failed")
    return {
        "design": design,
        "identify": Q(identified, 2 * unit),
        **rates,
        "gain_over_majority": rates["mixture"] - rates["majority"],
        "gain_over_commit": rates["mixture"] - rates["commit"],
    }


def optimum(rows, name):
    top = max(r[name] for r in rows)
    return {"value": top, "designs": [r["design"] for r in rows if r[name] == top]}


def main():
    a, b = [identify(env) for env in WORLDS]
    rows = [evaluate(WORLDS, design) for design in partitions(BUDGET)]
    if len(rows) != 77 or len({r["design"] for r in rows}) != 77:
        raise ArithmeticError("incomplete design search")
    return {
        "worlds": [a, b],
        "same_through_two": a["ordered"] == b["ordered"],
        "opposite_weak": all(
            (a["posterior_A"][i] - Q(1, 2)) * (b["posterior_A"][i] - Q(1, 2)) < 0
            for i in (2, 3)
        ),
        "budget": BUDGET,
        "history": HISTORY,
        "scope": "Fixed allocations. Identification uses only calibration. Accuracy includes all four current signals. Ties favor the first environment and A.",
        "conditions": "Conditional iid reports, independent tools, two distinct atoms with positive mass. A missing atom or coincident rates destroys recovery. The order u > 1/2 > 1-v fixes the label permutation.",
        "best": {k: optimum(rows, k) for k in ("identify", "mixture", "commit")},
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2, default=str))
