"""TAILORBIRD. Four repairable likelihood ratios for a switching observation."""

import json
from itertools import product

import rtm_repair_memodaydory_bobwhite as b

GAIN = (6, 5, 6, 4)
EVENTS = list(product(b.ACTIONS, b.SIG))


def priors():
    return product((3, 7, 11, 14), (-5, 1, 5), (-5, 1, 5))


def initial(i, x, y):
    return ((16 - i, i), (8 - x, 8 + x), (8 - y, 8 + y), (1, 1))


def apply(factors, obs, undo=False):
    j, v = obs
    out = list(factors)
    u, w = out[j]
    a, c = 8 - GAIN[j] * v, 8 + GAIN[j] * v
    if undo:
        assert u % a == 0 and w % c == 0
        out[j] = (u // a, w // c)
    else:
        out[j] = (u * a, w * c)
    return tuple(out)


def sums(v):
    return v[0] + v[1], v[1] - v[0]


def prod_pair(a, b):
    return a[0] * b[0], a[1] * b[1]


def compact(factors):
    (gm, gp), u, v, t = factors
    us, ud = sums(u)
    vs, vd = sums(v)
    ua, ub = sums(prod_pair(u, t))
    va, vb = sums(prod_pair(v, t))
    plus = gp * ua * vs
    minus = gm * va * us
    a = gp * ub * vs
    b0 = gm * vb * us
    return (
        plus + minus,
        a + b0,
        plus - minus,
        a + gm * va * ud,
        b0 + gp * ua * vd,
        a - b0,
        plus + gm * vb * ud,
        minus + gp * ub * vd,
    )


def expand(start):
    return [
        start[0][g > 0] * start[1][x > 0] * start[2][y > 0] * start[3][t > 0]
        for g, x, y, t in b.LATENT
    ]


def moments(w):
    return (
        sum(w),
        b.moment(w),
        b.moment(w, 0),
        b.moment(w, 1),
        b.moment(w, 2),
        *(
            sum(t * h[3] * h[j] for t, h in zip(w, b.LATENT, strict=True))
            for j in range(3)
        ),
    )


def decide(m):
    z, s, *_ = m
    values = [
        max(8 * abs(s), abs(gain * cross))
        for gain, cross in zip(GAIN, (*m[5:], z), strict=True)
    ]
    return s > 0, b.choose(values)


def full(initial, history):
    w = expand(initial)
    for j, v in history:
        w = b.read(w, GAIN, j, v)
    return w


def study():
    n = flip = change = bits = 0
    for coords in priors():
        start = initial(*coords)
        for history in product(EVENTS, repeat=3):
            f = start
            for item in history:
                f = apply(f, item)
            old = compact(f)
            assert old == moments(full(start, history))
            first = history[0]
            opposite = (first[0], -first[1])
            repair = apply(apply(f, first, True), opposite)
            new = compact(repair)
            w = full(start, (opposite, *history[1:]))
            assert new == moments(w)
            assert decide(new)[1] == b.choose(b.values(w, GAIN))
            rollback = apply(apply(repair, opposite, True), first)
            redo = apply(apply(rollback, first, True), opposite)
            assert f == rollback and repair == redo
            flip += decide(old)[0] != decide(new)[0]
            change += decide(old)[1] != decide(new)[1]
            bits = max(bits, sum(v.bit_length() for pair in f for v in pair))
            n += 1
    return {
        "n": n,
        "flip": flip,
        "change": change,
        "max_integer_bits": bits,
        "restored": True,
        "exact": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
