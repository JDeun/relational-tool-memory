"""When looking two diagnostics ahead changes the first decision."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_snowfinchbird as v

C = 4096


def costs(t, obs, z):
    a = v.r.f.plus(t)
    mass = a[2]
    base = C * v.risk(a)
    first = 6 * mass * z
    second = 6 * mass * z * z
    best = second
    extra = 0
    for p in obs:
        t1 = v.update(t, p)
        a1 = v.r.f.plus(t1)
        stop = C * v.risk(a1)
        pay = 6 * a1[2] * z + C * sum(v.risk(v.merge(t1, k)) for k in obs)
        first += stop
        second += pay
        best += min(stop * z, pay)
        if pay < stop * z:
            extra += a1[2]
    now = base * z * z
    assert best <= second and best <= first * z
    if C * (v.risk(a) - sum(v.risk(row) for row in t)) <= 6 * mass:
        assert best >= now
    greedy = best if first < base * z else now
    return (
        (now, first * z, second, greedy, min(now, best)),
        (mass * z + extra if best < now else 0),
        (mass * z + extra if first < base * z else 0),
        int(first >= base * z and best < now),
    )


def study():
    obs, z = v.groups(True)
    sums = []
    optimal = greedy = 0
    cases = []
    for j, row in enumerate(v.r.table()[0]):
        scores, a, b, found = costs(v.features(row), obs, z)
        sums.append(scores)
        optimal += a
        greedy += b
        if found:
            cases.append(j)
    den = 4 * z * z * z * C * 6
    results = [Q(x, den) for x in v.r.f.plus(sums)]
    assert results[-1] <= min(results[:-1])
    return {
        "loss": results,
        "extra": Q(optimal, 4 * z * z),
        "greedy": Q(greedy, 4 * z * z),
        "exceptions": len(cases),
        "examples": cases[:3],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
