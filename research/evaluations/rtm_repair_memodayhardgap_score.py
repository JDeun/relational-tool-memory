"""R9582. Exploratory sensitivity of the already observed hard-choice means."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayreadoutcome_policy as r
from rtm_prefix_locks import PINS

REG = "fb6bd7d0118e7e4c8259d563909d302be0621dbf"
NAMES = ("score", "verify")


def file(n, label):
    if n not in (9582, 9583) or label != NAMES[n - 9582]:
        raise ValueError("Unknown sensitivity stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayhardgap-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9582]), PINS[n])


def panel(values, seed, draws=4096):
    # Same paired history and context draws for every method in a panel.
    if (
        values.ndim != 5
        or values.shape[:3] != (2, 5, 2)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Incomplete hard selection context table")
    n, c = values.shape[-2:]
    if n < 2 or c < 2:
        raise ValueError("Cannot leave out the only cluster")
    diff = (values[:, :1] - values[:, 1:]).swapaxes(1, 2)
    point = diff.mean(-2)
    total = point.sum(-1)
    drop = (total[..., None] - point) * c / (c - 1)
    rng = np.random.default_rng(seed)
    history = rng.integers(n, size=(draws, n))
    contexts = rng.integers(c, size=(draws, c))
    flat = np.moveaxis(diff, -2, 0).reshape(n, -1)
    out = np.empty((draws, *total.shape))
    for start in range(0, draws, 128):
        batch = slice(start, start + 128)
        counts = np.stack([np.bincount(x, minlength=n) for x in history[batch]])
        sums = (counts @ flat).reshape(len(counts), -1, c)
        res = np.take_along_axis(sums, contexts[batch, None, :], axis=2).sum(-1)
        out[batch] = res.reshape(-1, *total.shape) / n
    return total, drop, np.moveaxis(out, 0, -1)


def interval(values):
    return np.moveaxis(np.quantile(values, (0.025, 0.975), axis=-1), 0, -1)


def report():
    ctx = r.read(9580)["context"][:, :, :, :, 0]
    rows = [panel(x, 958201 + j) for j, x in enumerate(ctx)]
    gap, drop, draws = [np.stack(v) for v in zip(*rows, strict=True)]
    return {
        "run": 9582,
        "registration": REG,
        "sources": [PINS[9580], PINS[9581]],
        "seeds": [958201, 958202],
        "layout": "Post hoc. Panel, model, cache, learned X/Z and plain X/Z, resample or omitted context. Positive favors the internal hard choice. bestBounds reselects the best direct comparator per resample. Not a held-out gate.",
    }, {
        "gap": gap,
        "drop": drop,
        "draws": draws,
        "bounds": interval(draws),
        "bestBounds": interval(draws.min(-2)),
        "lowestDrop": drop.min((-1, -2)),
    }


if __name__ == "__main__":
    io.save(file(9582, "score"), *report())
