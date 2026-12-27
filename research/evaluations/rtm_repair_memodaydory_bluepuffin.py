"""Conditional integration and stratification under known observation probabilities."""

import json

import rtm_repair_memodaydory_lemonfinch as l


def trial(w):
    p, mu = l.moments(w)
    second = sum(m * d * d for m, d in l.conflicts(w))
    general = p - mu**2
    integrated = second - mu**2
    targeted = p * second - mu**2
    assert 0 <= targeted <= integrated <= general
    vals = [general, integrated, targeted]
    return {
        "prior": w,
        "probability": float(p),
        "variance": list(map(float, vals)),
        "n": [l.needed(mu, t) for t in vals],
    }


def study():
    return [trial(w) for w in l.PRIORS]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
