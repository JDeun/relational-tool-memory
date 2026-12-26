"""R6838. Compare a learned residual intervention with its own derivative."""

import numpy as np
import rtm_repair_impulse_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6838, "policy")


def contrast(raw):
    a = raw.astype(float)
    if a.shape[1:3] != (2, 2) or not np.isfinite(a).all():
        raise ValueError("Unexpected prompt layout")
    d = a[:, 0] - a[:, 1]
    return (d[:, 0] - d[:, 1]) / 4


def read(data, run, j):
    if (
        run["base"].shape != (96, 2, 2, 2)
        or run["signed"].shape != (48, 2, 2, 2, 2)
        or run["gradient"].shape[:4] != (96, 2, 2, 2)
        or not run["scale"] > 0
    ):
        raise ValueError("Incomplete model outputs")
    np.testing.assert_array_equal(run["coef"], run["restoredCoef"])
    raw = contrast(run["base"][48:])
    off = raw[:, 0] - raw[:, 1]
    f = contrast(run["signed"])
    diff = f[..., 0] - f[..., 1]
    norm = np.linalg.norm(run["coef"])
    z = (diff[:, 0] - diff[:, 1]) * (norm / (2 * src.SCALE * run["scale"]))
    x = contrast(run["gradient"][48:]) / run["scale"]
    approx = (x * run["coef"]).sum((-1, -2))
    rotated = (x * run["rotated"]).sum((-1, -2))

    def probability(v):
        return np.clip(0.5 + 0.5 * v, 0, 1)

    internal = probability(z)
    probs = np.stack(
        [
            internal,
            probability(approx),
            data["middle"][j],
            np.exp(-np.logaddexp(0, -off)),
            np.full(48, 0.5),
            data["p"][j, data["index"]].mean(1),
            probability(rotated),
            data["contrast"][j],
            internal,
            internal,
            internal,
            internal,
        ]
    )
    return {
        "probability": probs,
        "z": z,
        "approx": approx,
        "off": off,
        "rotated": rotated,
        "pair": diff,
    }


def choose(probability, h):
    if (
        probability.shape != (2, 12, 48)
        or h.shape != (48, 2, 2, 16, 2, 2)
        or not np.isfinite(h).all()
        or not np.isfinite(probability).all()
        or probability.min() < 0
        or probability.max() > 1
    ):
        raise ValueError("Expected probabilities and aligned channels")
    work = np.broadcast_to(h, (12, *h.shape)).copy()
    work[8, ..., 1] = 0
    work[9, ..., 0] = 0
    work[10, ..., 0, :] *= -1
    work[11] = work[10]
    work[11, ..., 0, :] *= -1
    np.testing.assert_array_equal(work[0], work[11])
    x, y = np.moveaxis(work.sum(-1), -1, 0)
    r = probability[..., None, None, None]
    margin = r * x - (1 - r) * y
    signs = (margin > 1e-12).astype(np.int8) - (margin < -1e-12)
    np.testing.assert_array_equal(signs[:, 0], signs[:, 11])
    return signs


def report():
    data = io.load(src.DEST, PINS[6835])
    rows = []
    for j, m in enumerate(src.MODELS):
        a = io.load(src.file(j + 6836, m), PINS[j + 6836])
        rows.append(read(data, a, j))
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    out["choice"] = choose(out["probability"], data["history"])
    return {
        "run": 6838,
        "registration": REG,
        "sources": [PINS[n] for n in (6835, 6836, 6837)],
        "models": src.MODELS,
        "readers": src.READERS,
        "layout": "Live residual estimate z, its derivative approximation, native and rotated estimates by model and request. Probability by model, reader and request. Decision adds damage, population and path. No explicit priority label or clean payoff.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
