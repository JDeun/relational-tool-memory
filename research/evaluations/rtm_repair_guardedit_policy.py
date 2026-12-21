"""R7198. Guard a marginal correction by stability across the calibration posterior."""

import numpy as np
import rtm_repair_latetrust_policy as src

old, io, PINS = src.old, src.io, src.PINS
REG = "84a22c90fba974bfa9abd80a647e6d95a4a307d1"
H, EPS = old.H, old.EPS
FLOOR = np.array([0.0, 0.75, 0.90])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-guardedit-{label}.json"


DEST = file(7198, "policy")


def switch(q, c, r, s):
    """Return decisions in first-observed then second-observed order.

    Errors in units of 1/25 have weights A, B, B, D. A-B and B-D
    need not be positive, but A-D is always 15. Normalize only for
    the numerical tie convention. At a zero-probability endpoint
    cancel the common factor as in the original posterior.
    """
    a = 16 + 4 * c
    b = 4 * (1 - c)
    d = 1 + 4 * c
    same = r == s
    total = q * (a + 7 * d) + 2 * (1 - q) * b
    both = same & (r < 0) & (q * (a - 7 * d) > 2 * EPS * total)
    mixed = 8 * q * b + (1 - q) * (a + d)
    single = ~same & (((1 - q) * 15 - 6 * q * b > 2 * EPS * mixed) | (mixed == 0))
    return np.stack((both | (single & (r < 0)), both | (single & (s < 0))), -1)


def decide(q, posterior, matches):
    if (
        q.shape != (4, 16)
        or posterior.shape != (17, 5)
        or matches.shape != (4, 2, 2, 16)
        or not np.isin(matches, (-1, 1)).all()
        or not ((q >= 0) & (q <= 1)).all()
        or (posterior < 0).any()
        or not np.allclose(posterior.sum(1), 1, atol=EPS, rtol=0)
    ):
        raise ValueError("Expected valid calibration probabilities and observed signs")
    grid = old.cal.GRID
    estimate = posterior @ grid
    out = np.empty((17, 4, 2, 2, 2, 3, 16), np.int8)
    support = np.empty((17, 4, 2, 2, 2, 16, 2))
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        r, s = matches[w, v, b], matches[w, 1 - v, t]
        center = switch(q[w], estimate[:, None], r, s)
        vote = switch(q[w], grid[:, None], r, s)
        weight = np.einsum("kg,gsj->ksj", posterior, vote)
        flip = center[:, None] & (weight[:, None] >= FLOOR[None, :, None, None] - EPS)
        if v:
            flip = flip[..., ::-1]
            weight = weight[..., ::-1]
        updated = np.where(flip, -H[w], H[w])
        out[:, w, v, b, t] = np.all(updated[..., None, :] == H, axis=-1).argmax(-1)
        support[:, w, v, b, t] = weight
    return {"state": out, "support": support}


def report():
    prior = io.load(src.DEST, PINS[7192])
    posterior = io.load(old.cal.DEST, PINS[7159])["posterior"][1]
    f = decide(prior["q"], posterior, prior["matches"])
    if not np.array_equal(f["state"][..., 0, :], prior["state"][..., 6, :]):
        raise ValueError("Closed form differs from the existing rule")
    return {
        "run": 7198,
        "registration": REG,
        "sources": [PINS[7159], PINS[7192]],
        "floors": FLOOR.tolist(),
        "layout": "Prior trusted edit, then guarded edits by minimum calibration mass supporting reversal. Support is measured per archive label using the calibration observations alone as weights.",
    }, f


if __name__ == "__main__":
    io.save(DEST, *report())
