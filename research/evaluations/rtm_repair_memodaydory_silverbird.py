"""SILVERBIRD. Two independently offset actions with correlated compliance."""

import json
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_cranesbill import channel


def gain(match):
    return (8 * match - 1) / 7


def stats(mode):
    p, a, b = Q(5, 8), Q(13, 16), Q(3, 4)
    rate = [Q(k, 16) for k in (3, 1, 2, 10)]
    # Conditional on three normalized reports, integrate offsets explicitly.
    # Unexecuted raw copies equal x (or x XOR offset in the aware case).
    out = [Q(0)] * 6
    for x, i, j in product(range(8), repeat=3):
        w = channel(p, x)
        if mode == "shared":
            # shared dropout of accuracy: both fresh reports wrong with probability 3/16.
            w *= (
                a * (i == 0) * (j == 0)
                - Q(1, 16) * (i == 0) * (j == 0)
                + Q(1, 112) * (i == 0) * (j != 0)
                + Q(3, 112) * (i == j != 0)
            )
        else:
            w *= channel(a, i) * channel(b, j)
        for mask, weight in enumerate(rate):
            first = mask & 1
            second = mask & 2
            aware = mode == "aware"
            live1 = first or aware
            live2 = second or aware
            y = i if first else x
            z = j if second else x
            row = (
                Q(7, 8) * bool(live1),
                Q(7, 8) * bool(live2),
                Q(49, 64) * bool(live1 and live2),
                Q(x == y) if live1 else Q(1, 8),
                Q(x == z) if live2 else Q(1, 8),
                Q(y == z) if live1 and live2 else Q(1, 8),
            )
            for k, t in enumerate(row):
                out[k] += weight * w * t
    return out


def infer(row):
    a, b, both, x, y, z = row
    scale = Q(8, 7)
    m, n, k = a * scale, b * scale, both * scale**2
    s, t, u = gain(x) / m, gain(y) / n, gain(z) / k
    return {"execution": [m, n, k], "squared": [s * t / u, s * u / t, t * u / s]}


def study():
    truth = [gain(p) ** 2 for p in (Q(5, 8), Q(13, 16), Q(3, 4))]
    test = {mode: infer(stats(mode)) for mode in ("raw", "aware", "shared")}
    # A global XOR offset merely permutes the eight uniform latent states.
    hist = lambda mask: sorted(r ^ mask for r in range(8))
    return {
        "truth": truth,
        "test": test,
        "same_latent_distribution": hist(1) == hist(0),
        "accuracy": [channel(Q(5, 8), h) for h in (0, 1)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
