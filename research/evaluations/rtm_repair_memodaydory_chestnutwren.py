"""Re-drawn route moments, plus failures under heterogeneous gains and copied noise."""

import json
from itertools import product

from rtm_repair_memodaydory_tawnytern import (
    GAINS,
    MEANS,
    SIG,
    WEIGHTS,
    Q,
    law,
    moments,
    root,
    solve,
)


def single(p):
    return {(z, u): sum(p[z, u, v] for v in SIG) for z, u in product(SIG, repeat=2)}


def redraw(p):
    mu, a, b, c, t = moments(p)
    if b == mu * a:
        return None
    total = (t - mu * c) / (b - mu * a)
    both = total * a - c
    gap = root(total**2 - 4 * both)
    high = (total + gap) / 2
    low = total - high
    ef = 2 * (a - low) / gap - 1
    return ef, mu / ef, gap / (2 * high), high


def study():
    good = held = 0
    for i, w, d in product(range(2), WEIGHTS, GAINS):
        p = law(i, w, d, mode="fresh")
        sol = redraw(p)
        if w:
            assert sol == (*MEANS[i], w, d)
            good += 1
        else:
            assert sol is None
            held += 1
    a = law(0, 1, Q(1))
    b = law(1, Q(7, 17), Q(17, 18))
    assert single(a) == single(b) and a != b
    copy = law(1, Q(7, 17), Q(17, 18), mode="copy")
    assert a == copy and solve(copy)[:2] == MEANS[0]
    # Equal first and second moments with tap-specific gains.
    u = law(0, Q(243, 247), Q(247, 486), Q(0))
    v = law(1, Q(1, 4), Q(7, 9), Q(10, 27))
    assert u == v
    return {
        "recovered": good,
        "held": held,
        "one_equal": True,
        "two_equal": False,
        "wrong_copy": list(map(str, solve(copy))),
        "equal_gain_violation": list(map(str, moments(v))),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
