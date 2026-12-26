"""R6166. Distribution of past counts at each time, independent of the current case."""

from math import comb

import numpy as np
import rtm_repair_window_check as audit
import rtm_repair_window_policy as policy

PINS = policy.PINS
io = policy.io
DEST = policy.data.file(6166, "window-history")
L = 128


def sequences():
    a = np.repeat([0, 0, 1, 0], L)
    return np.stack([a, 1 - a])


def pmf(n, p):
    return np.array([comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])


def prior_count(states, n, p):
    if not 0 < n <= L:
        raise ValueError("Invalid memory depth")
    cum = np.pad(np.cumsum(states, axis=1), ((0, 0), (1, 0)))
    # At position t, count high-noise past requests in [t-n,t).
    high = cum[:, L:-1] - cum[:, L - n : -1 - n]
    mix = np.stack([np.convolve(pmf(n - h, p[0]), pmf(h, p[1])) for h in range(n + 1)])
    dist = mix[high]
    np.testing.assert_allclose(dist.sum(-1), 1, atol=1e-13, rtol=0)
    return high, dist


def report():
    p = io.load(policy.DEST, PINS[6164])
    states = sequences()
    out = {"states": states}
    gaps = []
    for n in policy.WINDOWS:
        h, v = prior_count(states, n, p["rates"])
        gaps.append(audit.verify(n, v, p[f"take{n}"]))
        out[f"high{n}"] = h
        out[f"pmf{n}"] = v
    return {
        "run": 6166,
        "registration": policy.REG,
        "source": PINS[6164],
        "audit": gaps,
        "layout": "Environment-only probability law. States include 128 warmup requests. High and PMF rows start at first graded request and exclude that request. Opposite sequences are equally weighted.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
