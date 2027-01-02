"""Cross-moment and the symmetry that hides inhibition in force-only records."""

import json
from itertools import product

import rtm_repair_memodaydory_kestrelowl as a

Q, S = a.Q, a.SIG


def cross(q, c, lag, d):
    out = []
    for k in range(1, 5):
        val = Q(0)
        for u, v in product(S, repeat=2):
            val += (
                (1 + u * v * lag**d)
                * a.moment(k, u, q, 0)
                * a.moment(k, v, q, 1)
                * c
                / 4
            )
        out.append(val)
    r = 1 - 2 * q
    assert out == [c * r * r * lag**d, 0, 0, -c * r * q * lag**d]
    return [q, c, lag, d, out, not min(out[:3]) <= out[-1] <= max(out[:3])]


def likelihood(cmd, obs, k, c, lag):
    w = [Q(1, 2)] * 2
    for x, y in zip(cmd, obs, strict=True):
        z = [
            p * (1 + y * c * a.moment(k, s, Q(1, 3), x)) / 2
            for p, s in zip(w, S, strict=True)
        ]
        w = [
            sum(p * (1 + lag * u * v) / 2 for p, u in zip(z, S, strict=True)) for v in S
        ]
    return sum(w)


def study():
    phi = Q(3, 4)
    c = Q(4, 5)
    rows = [
        cross(q, v, p, d)
        for q, v, p, d in product(
            (Q(1, 3), Q(1, 4)), (c, Q(0), -c), (phi, Q(0), -phi), (1, 2, 3)
        )
    ]
    checks = 0
    for n in range(1, 4):
        for cmd in product((1, 2), repeat=n):
            for obs in product(S, repeat=n):
                assert likelihood(cmd, obs, 1, c, phi) == likelihood(
                    cmd, obs, 4, c, phi
                )
                checks += 1
    assert rows[0][-2][-1] == rows[18][-2][0] == -Q(1, 15)
    return {"rows": rows, "checks": checks}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
