"""ALMOND. Integer predictive values for choosing which wire to test."""

import json
from fractions import Fraction
from functools import cache
from itertools import product

S = (-1, 1)
HYPS = tuple(product((0, 1), repeat=3))
HIST = tuple(product(S, repeat=3))
PAIRS = tuple(product(S, repeat=2))
CONTROL = tuple(product(S, repeat=4))
ACTIONS = (0, 1, -1)
SCALE = 4 * 16**3 * 32
MODES = ("adaptive", "fixed", "passive", "gini")


def prior(p):
    return tuple(
        p.numerator ** sum(h) * (p.denominator - p.numerator) ** (3 - sum(h))
        for h in HYPS
    )


def response(h, a):
    r, b, c = h
    x, y, e, s = a
    t = (x, y)[r]
    return 16 + 5 * t + 2 * b + 6 * t * e * s**c


@cache
def likelihood(a):
    return tuple(response(h, a) for h in HYPS)


def children(w, a):
    pos = tuple(x * t for x, t in zip(w, likelihood(a), strict=True))
    return tuple(x * 32 - y for x, y in zip(w, pos, strict=True)), pos


def front(h, x, y):
    u, v, w = h
    return (12 if u == x else 4) * (11 if v == y else 5) * (9 if w == x * y else 7)


def answer(w, h):
    """Answers in stop, normal −/+, reversed −/+ order. Ties choose first."""
    z = sum(w)
    u = h[0]
    base = [32 * z * front(h, x, y) for x, y in PAIRS]
    stop = max(range(4), key=base.__getitem__)
    total = sum(base)
    answers = [stop]
    gains = [64 * base[stop]]
    hits = [base[stop]]
    for s in ACTIONS[1:]:
        plus = [
            front(h, x, y) * sum(children(w, (x, y, u * x, s))[1]) for x, y in PAIRS
        ]
        minus = [a - b for a, b in zip(base, plus, strict=True)]
        answers.extend(max(range(4), key=t.__getitem__) for t in (minus, plus))
        hits.append(max(minus) + max(plus))
        gains.append(64 * hits[-1] - total)
    j = max(range(3), key=gains.__getitem__)
    return [ACTIONS[j], *answers], (
        gains[j],
        hits[j],
        total * int(j != 0),
        total * int(j == 2),
    )


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


@cache
def final(w):
    z = (0, 0, 0, 0)
    for h in HIST:
        z = add(z, answer(w, h)[1])
    return z


def purity(w, a):
    return sum(Fraction(sum(v * v for v in ws), sum(ws)) for ws in children(w, a))


def fixed(w, seq):
    if not seq:
        return final(w)
    return add(*(fixed(ws, seq[1:]) for ws in children(w, seq[0])))


@cache
def plan(w, n, mode):
    if not n:
        return None, final(w)
    if mode == "fixed":
        paths = product(CONTROL, repeat=n)
        seq, score = max(
            ((path, fixed(w, path)) for path in paths), key=lambda pair: pair[1][0]
        )
        return seq[0], score
    if mode not in MODES:
        raise ValueError("unknown policy")
    opts = CONTROL
    if mode == "passive":
        opts = tuple(a for a in opts if a[-1] == 1)
    if mode == "gini":
        opts = (max(CONTROL, key=lambda a: purity(w, a)),)

    def result(a):
        return add(*(plan(ws, n - 1, mode)[1] for ws in children(w, a)))

    return max(((a, result(a)) for a in opts), key=lambda pair: pair[1][0])


def evaluate(w, n, mode):
    a, (net, joint, calls, flip) = plan(w, n, mode)
    den = sum(w) * SCALE * 32**n
    if (
        net != 64 * joint - calls
        or not 0 <= flip <= calls <= den
        or not 0 <= joint <= den
    ):
        raise ArithmeticError("inconsistent integer mass")
    return {
        "first": a,
        "net": str(Fraction(net, 64 * den)),
        "joint": str(Fraction(joint, den)),
        "calls": str(Fraction(calls, den)),
        "flip": str(Fraction(flip, den)),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                str(p): {
                    str(n): {m: evaluate(prior(p), n, m) for m in MODES}
                    for n in range(3)
                }
                for p in (Fraction(1, 4), Fraction(1, 2))
            },
            sort_keys=True,
        )
    )
