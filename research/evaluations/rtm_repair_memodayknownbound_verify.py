"""R9508. Replay full binary trees in integers and verify the local half bound."""

from fractions import Fraction as F

import numpy as np
import rtm_repair_memodayknownbound_paths as m
from rtm_repair_memodayknown_verify import optimum

eq = np.testing.assert_array_equal


def check(saved, values, actions):
    best = max(range(9), key=values.__getitem__)
    # The common denominator per observation is 1024 for all six worlds.
    # Rows correspond to the matched, uninformative and reversed experiments.
    ctrl = ((384, 32), (208, 208), (32, 384))
    denominator = 2 * 1024**8
    gains = []
    for i, policy in enumerate((-1, best, 0)):
        result = [0] * 3
        total = [0] * 3
        queue = [((0, 0, 0, 0), [[1, 1] for _ in ctrl])]
        for _ in range(8):
            after = []
            for (t, d, c, e), weights in queue:
                ref = actions[t, d, c, e] if policy < 0 else c < policy
                for bit in (0, 1):
                    state = (t, d, c + 1, e + bit) if ref else (t + 1, d + bit, c, e)
                    new = []
                    for w, errors in zip(weights, ctrl, strict=True):
                        delta = errors if ref else (392, 392)
                        new.append(
                            [
                                n * (p if bit else 1024 - p)
                                for n, p in zip(w, delta, strict=True)
                            ]
                        )
                    after.append((state, new))
            queue = after
        for j, (state, w) in enumerate(queue):
            eq(saved["state"][i, j], state)
            if w[0] != w[2][::-1]:
                raise AssertionError("Swapped latent likelihoods differ")
            flip = w[0][1] > w[0][0]
            for s, (a, b) in enumerate(w):
                if F(saved["mass"][i, j, s]) != F(a + b, denominator):
                    raise AssertionError("Unexpected ordered path mass")
                total[s] += a + b
                if flip:
                    result[s] += state[1] * (b - a) * 352
        if total != [denominator] * 3:
            raise AssertionError("Not a probability distribution")
        gain = [F(n, 392 * denominator) for n in result]
        if gain != [values[policy] - F(51, 2), 0, F(51, 2) - values[policy]]:
            raise AssertionError("Incorrect excess reward")
        eq(saved["gain"][i], list(map(str, gain)))
        eq(saved["worstLoss"][i], str(-min(gain)))
        gains.append(gain)
    mix = F(saved["mix"].item())
    mixed = [mix * g for g in gains[0]]
    eq(saved["mixedGain"], list(map(str, mixed)))
    if not 0 <= mix <= 1 or mixed != [F(1, 10), 0, -F(1, 10)]:
        raise AssertionError("Invalid boundary")
    return gains


def report():
    values, actions = optimum()
    check(m.read(9507), values, actions)
    eq(m.prior.read(9501)["exact"], list(map(str, values)))
    # Pair a latent regime in matched with its opposite in swapped. Under
    # equal world weights, these are integer masses for a *single* site.
    keep = np.zeros(3, np.int64)
    flip = np.zeros(3, np.int64)
    for q in (1, 12):
        err = 13 - q
        for changed, weight in ((0, 32 - q), (1, q)):
            for bad, freq in ((0, 32 - err), (1, err)):
                dst = flip if changed else keep
                dst[0] += weight * freq
                dst[1 + (bad ^ changed)] += weight * freq
    if not (keep >= flip).all():
        raise AssertionError("No common old-direction bound")
    return {
        "run": 9508,
        "registration": m.REG,
        "sources": [m.PINS[9501], m.PINS[9507]],
        "layout": "Pair matched and swapped regimes with equal likelihood. Target masses for unobserved, agreement and conflict, in units of 1/2048. Bound in expected correct targets. Conditional on the registered observation model.",
    }, {
        "keep": keep,
        "flip": flip,
        "paths": np.asarray(768),
        "reproduced": np.asarray(True),
        "maxAtLossLimit": np.asarray(0.1),
    }


if __name__ == "__main__":
    m.io.save(m.file(9508, "verify"), *report())
