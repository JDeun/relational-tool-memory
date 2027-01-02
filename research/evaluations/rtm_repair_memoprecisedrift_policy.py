"""R7897. Let early vs recent audit evidence determine how much history to use."""

from fractions import Fraction
from math import comb

import numpy as np
import rtm_repair_memopreciseaudit_policy as old

io, PINS, src = old.io, old.PINS, old.src
REG = "4a8313d1a29c4ed971ddfafebc9951f22cda2431"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoprecisedrift-{label}.json"


DEST = file(7897, "policy")
NAMES = ("mixture", "pooled", "recent", "average", "pooled last", "ignore")


def estimates(i, j):
    if i not in range(9) or j not in range(5):
        raise ValueError("Expected early eight and recent four")
    together = Fraction(1, 13 * comb(12, i + j))
    separate = Fraction(1, 9 * comb(8, i) * 5 * comb(4, j))
    full = Fraction(1 + i + j, 14)
    short = Fraction(1 + j, 6)
    mix = (together * full + separate * short) / (together + separate)
    return tuple(map(float, (mix, full, short, (full + short) / 2)))


def policy():
    forecast = np.array([estimates(i, j) for i, j in np.ndindex(9, 5)]).reshape(9, 5, 4)
    i, j, a, b = np.indices((13, 13, 9, 5)).reshape(4, -1)
    early, late = old.RATES.T
    r = old.ERROR
    joint = old.law(12, early)[i] * old.law(12, late)[j]
    earlier = np.stack([old.law(8, prob)[a] for prob in (r, 0.45 - r)])
    prob = (earlier * old.law(4, r)[b])[:, :, None, :] * joint[None, :, :, None]
    risks = forecast[a, b][:, [0, 1, 2, 3, 1, 1]]
    left, right = (1 + i[:, None]) / 14, (1 + j[:, None]) / 14
    action = np.zeros((2, 5, 4, 6, 3, 2))
    for asked, q in ((1, 0.5 + 0.5 * np.sign(i - j)), (2, 0.5 + 0.5 * np.sign(j - i))):
        update = risks < np.maximum(left, right)
        update[:, 5] = False
        post_left = np.where(update & (asked == 1), risks, left)
        post_right = np.where(update & (asked == 2), risks, right)
        swap = 0.5 + 0.5 * np.sign(post_right - post_left)
        swap[:, 4] = update[:, 4] & (asked == 1)
        swap[:, 5] = 0
        for slot, flag in ((0, ~update), (asked, update)):
            for k, weight in enumerate((1 - swap, swap)):
                action[..., slot, k] += np.einsum(
                    "snar,np->sarp", prob, q[:, None] * flag * weight, optimize=True
                )
    np.testing.assert_allclose(action.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    return {"action": action, "forecast": forecast, "rates": old.RATES, "error": r}


def report():
    x = policy()
    prev = io.load(old.DEST, PINS[7894])["action"]
    np.testing.assert_allclose(
        x["action"][0][:, :, [1, 4, 5]], prev[:, :, [4, 0, 2]], rtol=0, atol=1e-12
    )
    return {
        "run": 7897,
        "registration": REG,
        "sources": [PINS[7894]],
        "policies": NAMES,
        "layout": "Stable/shifted old checks, source pair, recheck error, policy, replacement and swap. Forecast by early and recent errors, policy 0 to 3.",
    }, x


if __name__ == "__main__":
    io.save(DEST, *report())
