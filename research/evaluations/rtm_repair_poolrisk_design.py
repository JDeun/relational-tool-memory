"""R6863. Choose 16 paid checks from old records before current responses."""

import numpy as np
import rtm_repair_poolrisk_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6863, "design")


def laws(history):
    if (
        history.shape[-2:] != (24, 24)
        or history.dtype.kind not in "iu"
        or not np.isin(history, np.arange(4)).all()
    ):
        raise ValueError("Invalid past observations")
    p = ((history[..., None] == np.arange(4)).sum(-2) + 0.5) / 26
    q = 0.5 * (p[..., [1, 0, 3, 2]] + p[..., [2, 3, 0, 1]])
    return p, q


def design(p, q):
    if (
        p.shape != q.shape
        or p.shape[-2:] != (16, 4)
        or not (p > 0).all()
        or not (q > 0).all()
    ):
        raise ValueError("Expected positive support distributions")
    distance = np.round(((p - q) ** 2 / (p + q)).sum(-1), 12)
    order = np.argsort(-distance, axis=-1, kind="stable")
    top = np.argsort(order, axis=-1) < 8
    first = np.broadcast_to(np.arange(16) < 8, top.shape)
    spread = abs(
        2 * np.stack((p[..., 0] + p[..., 1], p[..., 0] + p[..., 2]), axis=-1) - 1
    )
    wide = spread[..., 1] > spread[..., 0] + 1e-12
    select = np.stack(
        [np.repeat(k[..., None], 2, axis=-1) for k in (top, first)]
        + [np.stack((~wide, wide), -1)],
        axis=-3,
    )
    if not (select.sum((-1, -2)) == 16).all():
        raise ValueError("Budget mismatch")
    return {"distance": distance, "select": select}


def report():
    a = io.load(src.DEST, PINS[6862])
    p, q = laws(a["history"])
    return {
        "run": 6863,
        "registration": REG,
        "sources": [PINS[6862]],
        "strategies": src.METHODS[:3],
        "layout": "Forecasts p and q add a four-state axis. Selection by panel, batch, strategy, support task and axis. No purchased response.",
    }, {"p": p, "q": q, **design(p[..., :16, :], q[..., :16, :])}


if __name__ == "__main__":
    io.save(DEST, *report())
