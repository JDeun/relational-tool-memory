"""Shared, local and removable polarities with identical single-read error rates."""

import json

from rtm_repair_memodaydory_duneswift import Q, panel, walk


def mix(a, b, p):
    return tuple((1 - p) * x + p * y for x, y in zip(a, b, strict=True))


def rates():
    p = Q(1, 12)
    q = Q(1, 20)
    u = 2 * q * (1 - q)
    assert p + q - 2 * p * q == Q(1, 8)
    steady = [walk(q), walk(1 - q)]
    local = [mix(x, y, p) for x, y in zip(steady, steady[::-1], strict=True)]
    clean = [walk(u), walk(1 - u)]
    raw = [walk(Q(1, 8)), walk(Q(7, 8))]
    for k in range(33):
        yield {
            "raw": panel(raw, k),
            "fixed": mix(panel(steady, k), panel(steady[::-1], k), p),
            "local": panel(local, k),
            "reference": panel([(x, 2 * y) for x, y in clean], k),
        }


def study():
    rows = list(rates())
    data = {}
    for name in rows[0]:
        ok, avg = rows[0][name]
        worst, k = max((t[name][0], i) for i, t in enumerate(rows) if i)
        data[name] = {
            "clean": float(ok),
            "cost": float(avg),
            "one": float(rows[1][name][0]),
            "worst": float(worst),
            "k": k,
            "passed": ok >= Q(19, 20) and worst <= Q(1, 20),
        }
    return data


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
