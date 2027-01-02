"""Anonymous repeated routes recover fault rates but not the physical weights."""

import json

from rtm_repair_memodaydory_longpipit import ENV, Q, grid, law, root


def fresh(env, w, d, g, n=2):
    a, b = env
    e, f = (1 - w) * g, w * d

    def moment(j, k):
        return sum((1 + s * a) / 2 * (s * b) ** k * (e + s * f) ** j for s in (-1, 1))

    return [(moment(j, 0), moment(j, 1)) for j in range(n + 1)]


def solve(m):
    (_, mu), (x, y), (z, t) = m
    if y == mu * x:
        return None
    e = (t - mu * z) / (2 * (y - mu * x))
    f = root(z - 2 * e * x + e**2)
    a = (x - e) / f
    return a, mu / a, e, f


def study():
    good = held = 0
    for env, w, d, g in grid():
        s = solve(fresh(env, w, d, g))
        if w * d:
            assert s == (*env, (1 - w) * g, w * d)
            good += 1
        else:
            assert s is None
            held += 1
    a, b, c = Q(1, 2), Q(1, 4), Q(1, 3)
    assert fresh(ENV[0], a, a, a, 10) == fresh(ENV[0], b, Q(1), c, 10)
    assert fresh(ENV[0], a, a, Q(0), 3) == law(ENV[0], Q(1), b, Q(0))
    return {"good": good, "held": held, "same_through": 10, "mode_collision": True}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
