"""R7765. Relax shared channel scales for two explicit bilinear readouts only."""

import numpy as np
import rtm_repair_memoresidual_data as src

io, PINS = src.io, src.PINS
REG = "81b8262575255a38024522153106fd3c39fc4407"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memogainrange-{label}.json"


DEST = file(7765, "policy")


def extrema(e, coef, orientation, shared):
    if (
        e.ndim != 3
        or e.shape[1:] != (2, 3)
        or coef.shape != (3, 3)
        or orientation.shape != (len(e),)
        or not np.isin(orientation, [-1, 1]).all()
        or not np.isfinite(coef).all()
        or not np.isfinite(e).all()
    ):
        raise ValueError("Invalid bilinear domain")
    corners = np.asarray(list(np.ndindex(2, 2, 2))) + 0.5
    grid = 0.5 + 0.5 * np.asarray(list(np.ndindex(3, 3, 3)))

    def scores(x, w):
        left, right = x[:, 0], x[:, 1]
        v = left @ w
        if shared:
            return (v * right).sum(-1) * orientation[:, None]
        return (v @ right.transpose(0, 2, 1)).reshape(len(e), 64) * orientation[:, None]

    x = e[:, :, None, :] * (grid if shared else corners)
    product = scores(x, np.ones((3, 3)))
    mimic = scores(0.5 * np.tanh(16 * x), coef)
    y = np.stack((product, mimic), axis=1)
    endpoints = np.stack([y.min(-1), y.max(-1)], -1)
    return endpoints if shared else endpoints + np.array([-1e-13, 1e-13])


def policy(raw, ref):
    kernel = ref["kernel"]
    if kernel.shape != (2, 2, 3, 3) or len(raw) != 2:
        raise ValueError("Two readers required")
    bounds = []
    grid = []
    forced = []
    direction = np.tile(1 - 2 * src.ROWS[:, 4], 4)
    for r, k in zip(raw, kernel, strict=True):
        e = r["contextSignal"][:, 0].astype(float)
        if e.shape != (4, 1024, 2, 3):
            raise ValueError("Missing unscaled evidence")
        forced.append((e == 0).all(-1).any(-1))
        for shared, store in ((False, bounds), (True, grid)):
            store.append(
                extrema(e.reshape(-1, 2, 3), k[0], direction, shared).reshape(
                    4, 1024, 2, 2
                )
            )
    limits, trial = np.stack(bounds), np.stack(grid)
    if ((trial[..., 0] < limits[..., 0]) | (trial[..., 1] > limits[..., 1])).any():
        raise ValueError("Relaxation failed")
    return {"bounds": limits, "grid": trial, "forced": np.stack(forced)}


def inputs():
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7754)]
    return raw, io.load(src.file(7756, "policy"), PINS[7756])


def report():
    return {
        "run": 7765,
        "registration": REG,
        "sources": [PINS[i] for i in (7754, 7755, 7756)],
        "layout": "Backbone, world, display, method (product or surrogate), minimum and maximum. Relaxed endpoints padded outward by 1e-13. Shared grid uses 27 gain triples. No supervision.",
    }, policy(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
