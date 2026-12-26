"""SERIEMA. Value a prior estimated from independently forced devices."""

import json
import math
from collections import defaultdict

N = (0, 4, 16, 64, 256)
P = 19 / 32
R = 11 / 16
H = 8
COST = 1 / 64


def evidence(p):
    v = R * (2 * p - 1)
    return {-1: (1 - v) / 4, 0: 0.5, 1: (1 + v) / 4}


def transition(state, p):
    out = defaultdict(float)
    for i, mass in state.items():
        for j, w in evidence(p).items():
            out[i + j] += mass * w
    return dict(out)


def posterior(i):
    # Exchange the two groups when the sign of the evidence is negative.
    c = evidence(P)
    odds = (c[-1] / c[1]) ** abs(i)
    prob = (P + (1 - P) * odds) / (1 + odds)
    return prob if i >= 0 else 1 - prob


def policy(p, h=H):
    bias = abs(2 * p - 1)
    mass = [0.5, 0.0, 0.0]
    rate = (1 + R) / 4
    for k in range(h):
        reset = k < h - 1
        w = 0.5 ** (k + 1 + int(reset))
        mag = R ** (k + int(reset))
        raw = mag * (1 if k % 2 else bias)
        marg = (raw, max(raw, bias), mag * (1 if k % 2 else (bias + max(bias, R)) / 2))
        scores = [(1 + R * v) / 2 - int(j != 0) * COST for j, v in enumerate(marg)]
        best = max(range(3), key=scores.__getitem__)
        mass[best] += w
        rate += w * scores[best]
    return rate, mass


def audit(n, s, t):
    weighted = 0.0
    mass = [0.0, 0.0, 0.0]
    prior_error = 0.0
    for i in sorted(s):
        total = (s[i] + t[i]) / 2
        p = posterior(i)
        prior_error = max(
            prior_error, abs(p - (P * s[i] + (1 - P) * t[i]) / (2 * total))
        )
        net, z = policy(p)
        weighted += total * net
        for j in range(3):
            mass[j] += total * z[j]
    if abs(sum(mass) - 1) > 1e-10 or prior_error > 1e-10:
        raise ArithmeticError("bad law")
    gain = weighted - policy(0.5)[0]
    return {
        "forced": n,
        "posterior_error": prior_error,
        "net": weighted,
        "gain": gain,
        "actions": mass,
        "first_strict_gain": math.floor(n * COST / gain) + 1 if gain > 1e-14 else None,
    }


def study():
    left = right = {0: 1.0}
    out = []
    for n in range(max(N) + 1):
        if n in N:
            out.append(audit(n, left, right))
        left, right = transition(left, P), transition(right, 1 - P)
    return {"known": policy(P)[0], "unknown": policy(0.5)[0], "rows": out}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
