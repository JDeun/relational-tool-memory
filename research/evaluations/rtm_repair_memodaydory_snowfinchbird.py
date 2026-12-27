"""One extra session, exact conditional expected value and perfect-information bound."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_shriketit as s
from rtm_repair_memodaydory_shriketit import r

C = 65536
PRICES = (0, 1, 16, 64, 256)


def groups(only):
    seq = s.obs()
    table = s.merge(seq, s.reports if only else lambda x: x)
    obs = tuple(s.merge([(v, v) for v in table.values()], s.primitive).values())
    total = r.table()[2][0][-1]
    assert r.f.plus(obs) == (total,) * 4
    return obs, total


def features(row):
    return [(a + b, a + c, a + b + c + d) for a, b, c, d in row]


def risk(t, hold=False):
    a, b, z = t
    limit = z if hold else 3 * z
    return min(3 * a, 3 * (z - a), limit) + min(3 * b, 3 * (z - b), limit)


def update(t, p):
    return [tuple(v * q for v in row) for row, q in zip(t, p, strict=True)]


def merge(t, p):
    return tuple(
        sum(x * y for x, y in zip(col, p, strict=True)) for col in zip(*t, strict=True)
    )


def options(only, hold):
    obs, total = groups(only)
    vals = []
    for row in r.table()[0]:
        t = features(row)
        cur = r.f.plus(t)
        stop = risk(cur, hold)
        bound = sum(risk(v, hold) for v in t)
        query = sum(risk(merge(t, p), hold) for p in obs)
        assert bound * total <= query <= stop * total
        vals.append((cur[-1], stop, bound, query))
    return vals, total


def trial(only, hold):
    vals, total = options(only, hold)
    z = 4 * total
    assert sum(v[0] for v in vals) == z
    stop = Q(sum(v[1] for v in vals), 6 * z)
    results = []
    for c in PRICES:
        ask = save = check = loss = fixed = 0
        for mass, base, ideal, full in vals:
            cost = C * full + 6 * c * mass * total
            now = C * base * total
            cheap = C * (base - ideal) <= 6 * c * mass
            if cheap:
                assert now <= cost
            save += mass * int(cheap)
            ask += mass * int(cost < now)
            check += int(cost < now)
            loss += min(cost, now)
            fixed += cost
        den = C * 6 * z * total
        results.append(
            {
                "c": c,
                "always": Q(fixed, den),
                "optional": Q(loss, den),
                "prob": Q(ask, z),
                "certified": Q(save, z),
                "logs": check,
            }
        )
    return {"reports": only, "hold": hold, "stop": stop, "rows": results}


if __name__ == "__main__":
    print(
        json.dumps(
            [trial(o, h) for o in (True, False) for h in (False, True)],
            default=str,
            sort_keys=True,
        )
    )
