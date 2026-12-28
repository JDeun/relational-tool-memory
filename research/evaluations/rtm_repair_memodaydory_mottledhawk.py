"""Witness requirements for exact identification against all monotone alternatives."""

import json

import rtm_repair_memodaydory_tarntit as t

EDGES = tuple((x, x | i) for x in t.U for i in t.BITS if not x & i)


def boundary(y):
    return {
        i
        for i, v in enumerate(y)
        if all(y[i ^ b] != v for b in t.BITS if bool(i & b) == v)
    }


def monotone(y):
    return all(y[i] <= y[j] for i, j in EDGES)


def study():
    n = best = spent = tight = largest = flips = 0
    for pattern in t.antichains():
        y = t.table(pattern)
        anchors = boundary(y)
        _, history = t.learn(y.__getitem__)
        assert anchors <= history.keys()
        for a in anchors:
            other = list(y)
            other[a] = not other[a]
            assert monotone(other)
            flips += 1
        for i in t.U:
            assert any(
                y[j] == y[i] and (t.contains(i, j) if y[i] else t.contains(j, i))
                for j in anchors
            )
        n += 1
        best += len(anchors)
        spent += len(history)
        tight += len(history) == len(anchors)
        largest = max(largest, len(history) - len(anchors))
    # A single unobserved pulse defeats a monotone certificate.
    pulse = tuple(i == 3 for i in t.U)
    pred, log = t.learn(pulse.__getitem__)
    assert not monotone(pulse) and not pred and 3 not in log
    return {
        "total": n,
        "lower": best,
        "flips": flips,
        "cost": spent,
        "tight": tight,
        "gap": largest,
        "pulse": list(log),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
