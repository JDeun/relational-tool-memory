"""R7832. Measure value-guided probing against uniform and uncertainty-only priorities."""

import numpy as np
import rtm_repair_memocalcvalue_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "ebf925ce60e87019052c0b55e72084f2d4b54016229a7247abeabb0c4f16dc1a"
COMMIT = "90f7c609a9fbedeceed054f9be83cdf36612631c"
DEST = p.file(7832, "score")


def table(v, o):
    if (
        v.shape != (2, 64, 2, 2, 10)
        or o.shape != (2, 64, 2, 2, 10, 5)
        or not np.isin(v, [-1, 0, 1]).all()
        or not np.isin(o, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid decisions")
    acc = (1 + v * np.array([1, -1])[:, None, None]) / 2

    def combine(i, j):
        l = acc[:, :, :, None, i]
        r = acc[:, p.NEXT][:, :, None, :, j]
        return np.stack([0.5 * (l + r), l * r], -1)

    left = combine(1, 0)
    right = combine(0, 1)
    weight = (1 + o[..., None]) / 2
    once = weight * left[..., None, :] + (1 - weight) * right[..., None, :]
    y = np.concatenate(
        [once, combine(0, 0)[..., None, :], combine(1, 1)[..., None, :]], -2
    )
    return y.reshape(2, 16, 4, 2, 2, 10, 7, 2).mean((2, 3, 4))


def evaluate(x):
    g = table(x["vote"], x["order"])
    np.testing.assert_array_equal(g[:, :, :, 1], (g[:, :, :, 0] + g[:, :, :, 4]) / 2)
    np.testing.assert_array_equal(
        g[:, :, :, 1, 0], (g[:, :, :, 5, 0] + g[:, :, :, 6, 0]) / 2
    )
    d = g[:, :, 0, 0] - g[:, :, 0, 1]
    alt = g[:, :, 0, :1, 0] - g[:, :, 0, 2:4, 0]
    methods = g[:, :, :1, 0, 0] - g[:, :, [1, 2, 3, 7, 8, 9], 0, 0]
    a, b, c = adjusted(d), adjusted(alt), adjusted(methods)
    keep = (a <= 0.05).all(1) & (d.mean(1) >= 0.01).all(1)
    value = (b <= 0.05).all(1) & (alt.mean(1) >= 0.005).all(1)
    superior = (c <= 0.05).all(1) & (methods.mean(1) >= 0.02).all(1)
    return {
        "groups": g,
        "overall": g.mean(1),
        "gain": d.mean(1),
        "adjusted": a,
        "alternative": alt.mean(1),
        "alternativeAdjusted": b,
        "againstDirect": c,
        "keep": keep,
        "value": value,
        "superior": superior,
    }


def report():
    if PINS[7831] != LOCK:
        raise ValueError("Changed priorities")
    return {
        "run": 7832,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, group, method, priority (value, uniform, uncertainty, low margin, reverse, neither, both), metric (individual, both correct).",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
