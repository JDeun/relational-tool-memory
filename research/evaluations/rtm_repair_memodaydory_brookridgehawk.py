"""Bound pairwise victory at both endpoints of a feasible transition."""

import json

import numpy as np
import rtm_repair_memodaydory_jadebaymartin as e

SEEDS = range(177301001, 177301005)


def floor(parts, r, p, scale):
    row = np.arange(len(p))
    leader = p.argmax(1)

    def side(delta):
        raw = e.c.mix(parts, (r[0] + delta, r[1] - delta))
        z = raw.sum(1, keepdims=True)
        stable = z[:, 0] > 1e-14
        prob = raw / np.where(stable[:, None], z, 1.0)
        best = prob[row, leader]
        prob[row, leader] = -np.inf
        return np.maximum(0, best), np.where(stable, best - prob.max(1), -1.0)

    lo = side(-np.minimum(abs(scale), r[0]))
    hi = side(np.minimum(abs(scale), r[1]))
    best, diff = np.minimum(lo, hi)
    return np.minimum(best[::2] * diff[1::2], best[1::2] * diff[::2])


def certify(v, parts, r, p, scale):
    radius = e.bound(parts, r, v.u, scale)
    cheap = e.gap(p) > 2 * (radius[::2] + radius[1::2]) + 2e-12
    tight = floor(parts, r, p, scale) > 2e-12
    return cheap, tight


def trial(seed, k, trained, params, n=2048):
    counts = []

    def rule(v, parts, r, p, w, idx, scale):
        cheap, tight = certify(v, parts, r, p, scale)
        counts.extend(
            int(v.sum()) for v in (cheap, tight, tight & ~cheap, cheap & ~tight)
        )
        return cheap | tight

    result = e.trial(seed, k, trained, params, n, rule)
    result["info"]["bounds"] = counts
    assert counts[0] + counts[2] == result["info"]["work"][0]
    return result


def batch(seed):
    trained = e.c.fit(seed)
    params = e.i.calibrate(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
