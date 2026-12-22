"""R7564. Value of additional calls over a cross-panel no-repeat choice."""

import numpy as np
import rtm_repair_memovalue_policy as p
from rtm_repair_memobind_score import holm

io, PINS = p.io, p.PINS
DEST = p.file(7564, "score")
LOCK = "1f6497f3143812a6dc15503d3c50d640a2983272c9f6b47d009240eb6c3c5268"
COMMIT = "86287895cef32d397e496b25a997f20f0bb70226"

MASS = 2 * 20 * 20 * 5
DEN = 4 * MASS


def integrate(z):
    v, u, w, call, t = (z[k] for k in ("joint", "first", "last", "repeat", "past"))
    if (
        any(a.shape != (2, 2, 2, 32, 8, 2, 2) for a in (v, u, w, call, t))
        or call.dtype.kind != "b"
        or any(
            a.dtype.kind != "i" or not np.isin(a, (-1, 0, 1)).all() for a in (v, u, w)
        )
        or not np.array_equal(call, u * w != 1)
        or not np.isin(t, (0, 0.5, 1)).all()
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["readers"], p.NAMES)
        or not np.array_equal(z["options"], p.OPTIONS)
    ):
        raise ValueError("Inconsistent observations")
    counts = np.zeros(v.shape[:-2], np.int64)
    points = np.zeros((*counts.shape, 7), np.int64)
    l, r = np.rint(p.RATES.T * 20).astype(int)
    for truth, a, b in np.ndindex(2, 2, 2):
        weight = ((l if a != truth else 20 - l) * (r if b != truth else 20 - r)).sum()
        use = call[..., a, b]
        counts += weight * use
        side = (2 * t[..., a, b]).astype(np.int64)

        def mix(x, y, side=side):
            return side * x + (2 - side) * y

        joint = 2 * v[..., a, b]
        first, last = u[..., a, b], w[..., a, b]
        no = (joint, 2 * first, 2 * last, mix(first, last), mix(last, first))
        repeat = [
            np.where(use, mix(v[..., c, b], v[..., a, c]), joint)
            for c in (truth, 1 - truth)
        ]
        points += weight * (2 + (1 - 2 * truth) * np.stack((*no, *repeat), axis=-1))
    return points, counts.mean((3, 4)) / MASS


def contrast(diff):
    lang = diff.reshape(2, 2, 2, 32, 2, 4).sum((3, 5))
    style = diff.reshape(2, 2, 2, 2, 16, 8).sum((3, 5))
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    contrasts = signs @ style.reshape(8, 16).T
    raw = (abs(contrasts) >= abs(style.sum(-1)).reshape(1, 8)).mean(0).reshape(2, 2, 2)
    adj = holm(raw)
    full = 32 * 8 * 10 * DEN
    passed = (adj <= 0.05) & (lang > 0).all(-1) & (style.sum(-1) * 100 >= full)
    return {
        "language": 2 * lang / full,
        "paired": style,
        "p": raw,
        "adjusted": adj,
        "passed": passed,
    }


def evaluate(z):
    points, usage = integrate(z)
    total = points.sum((3, 4))
    base = total[..., :5]
    chosen = base[::-1].argmax(-1)
    control = np.take_along_axis(points, chosen[..., None, None, None], -1)[..., 0]
    target = control.sum((3, 4))
    clean, bad = total[..., 5], total[..., 6]
    slope = bad - clean
    root = np.divide(
        target - clean, slope, out=np.zeros_like(slope, float), where=slope != 0
    )
    in_range = (slope != 0) & (root >= 0) & (root <= 0.5)
    # The third outcome reuses the selected observation half the time.
    noise = 9 * clean + bad
    selective = np.stack((20 * clean, 2 * noise, noise + 10 * base[..., 0]), -1) / (
        20 * 256 * DEN
    )
    diff = 9 * points[..., 5] + points[..., 6] - 10 * control
    uplift = diff.mean((3, 4)) / (10 * DEN)
    per_call = np.divide(uplift, usage, out=np.zeros_like(usage), where=usage != 0)
    return dict(
        baseline=base / (256 * DEN),
        chosen=chosen,
        target=target / (256 * DEN),
        oracle=base.max(-1) / (256 * DEN),
        selective=selective,
        usage=usage,
        perCall=per_call,
        slope=slope / (256 * DEN),
        root=root,
        inRange=in_range,
        flatTie=(slope == 0) & (clean == target),
        **contrast(diff),
    )


def report():
    if LOCK != PINS[7563]:
        raise ValueError("Changed choices")
    return {
        "run": 7564,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Panel, model, reader. No-call index chosen on opposite panel. Probability root requires nonzero slope, rate in [0,0.5] uses inRange. perCall zero if usage is zero.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
