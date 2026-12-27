"""Paired net benefit and a one-sided variance bound under three fresh jump priors."""

import json
from fractions import Fraction as Q
from math import ceil

from rtm_repair_memodaydory_songheron import LOGS, dot, s

PRIORS = ((1, 1, 1), (1, 2, 3), (1, 6, 1))


def needed(mean, variance):
    return max(1, ceil(19 * variance / mean**2)) if mean > 0 else None


def conflicts(w):
    den = sum(w) * s.Z**2
    rows = [[s.chain(log, t) for t in s.TAU] for log in LOGS]
    for a in rows:
        d = [p * (x - y) for p, (x, y) in zip(w, a, strict=True)]
        z = [p * (x + y) for p, (x, y) in zip(w, a, strict=True)]
        for b in rows:
            v = list(map(sum, b))
            delta = dot(d, v)
            if (delta >= 0) != (sum(d) >= 0):
                yield Q(dot(z, v), den), Q(abs(delta), 2 * dot(z, v))


def moments(w):
    p = mean = Q(0)
    for mass, gain in conflicts(w):
        p += mass
        mean += mass * gain
    return p, mean


def trial(w):
    p, mu = moments(w)
    variance = p - mu**2
    return {
        "prior": w,
        "fix": (p + mu) / 2,
        "lost": (p - mu) / 2,
        "mean": mu,
        "var": variance,
        "n": needed(mu, variance),
    }


def study():
    return [trial(w) for w in PRIORS]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
