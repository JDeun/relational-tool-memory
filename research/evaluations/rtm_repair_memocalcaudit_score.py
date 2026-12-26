"""R7835. Measure consequences of trusting old and fresh tool records."""

import numpy as np
import rtm_repair_memocalcaudit_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "361b29a30c458e983979339764b053618c8903bb90a6b57b2676cb3f6ab386a7"
COMMIT = "90f7c609a9fbedeceed054f9be83cdf36612631c"
DEST = p.file(7835, "score")


def mix(v, common, a):
    if (
        v.shape != (2, 64, 2, 4, 9)
        or common.shape != (64, 2, 2)
        or a.shape != (2, 2, 5, 8)
        or not ((a >= 0) & (a <= 1)).all()
    ):
        raise ValueError("Invalid policy inputs")
    out = np.zeros((2, 2, 64, 2, 5, 9, 11))
    for t, stale, error in np.ndindex(2, 2, 2):
        h, b = t ^ stale, t ^ error
        wh = p.DRIFT if stale else 1 - p.DRIFT
        wb = 1 - p.QUALITY if error else p.QUALITY
        w = wh[:, None] * wb[None, :] / 2

        def points(version, slot, t=t):
            return ((1 + (1 - 2 * t) * v[:, :, version, slot]) / 2)[
                None, :, :, None, None, :, None
            ]

        first, second, pair = points(h, 0), points(b, 1), points(b, 2 + (h != b))
        choice = first + (second - first) * a[:, None, None, :, :, None, :]
        keep = np.where(
            common[None, None, :, h, b, None, None, None, None], pair, choice
        )
        out[..., :8] += w[..., None, None] * keep
        out[..., 8:9] += w[..., None, None] * pair
        out[..., 9:10] += w[..., None, None] * second
        out[..., 10:] += w[..., None, None] * choice[..., :1]
    return out.reshape(2, 2, 16, 4, 2, 5, 9, 11).mean(3)


def evaluate(z, x, common):
    np.testing.assert_array_equal(x["quality"], p.QUALITY)
    np.testing.assert_array_equal(x["drift"], p.DRIFT)
    g = mix(z["vote"], common, x["accept"])
    np.testing.assert_allclose(g[0, ..., 2], g[1, ..., 2], rtol=0, atol=1e-12)
    overall = g.mean(2)
    mean = g.mean((3, 4))
    difference = mean[:, :, :, 0, 0] - mean[:, :, :, 0, 1]
    both = mean.mean(0)
    alone = both[:, :, 0, 0] - both[:, :, 0, 4]
    other = both[:, :, :1, 0] - both[:, :, [1, 2, 3, 7, 8], 0]
    a = adjusted(difference[1, ..., None]).ravel()
    b = adjusted(alone[..., None]).ravel()
    c = adjusted(other)
    gain = difference.mean(2)
    keep = (a <= 0.05) & (gain[1] >= 0.005) & (gain[0] >= -0.0025)
    mixed = (b <= 0.05) & (alone.mean(1) >= 0.001)
    superior = (c <= 0.05).all(1) & (other.mean(1) >= 0.02).all(1)
    return {
        "groups": g,
        "overall": overall,
        "summary": mean.mean(2),
        "gain": gain,
        "adjusted": a,
        "gap": alone.mean(1),
        "againstSingle": b,
        "againstDirect": c,
        "keep": keep,
        "mixed": mixed,
        "superior": superior,
    }


def report():
    import rtm_repair_memocalctrust_policy as earlier

    if PINS[7834] != LOCK:
        raise ValueError("Changed acceptance rates")
    common = io.load(earlier.DEST, PINS[7828])["common"]
    return {
        "run": 7835,
        "registration": p.REG,
        "sources": [PINS[7825], PINS[7828], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Regime, model, family, drift, quality, method, policy. Average over both implementations, independent history and check errors.",
    }, evaluate(
        io.load(src.file(7825, "policy"), PINS[7825]), io.load(p.DEST, LOCK), common
    )


if __name__ == "__main__":
    io.save(DEST, *report())
