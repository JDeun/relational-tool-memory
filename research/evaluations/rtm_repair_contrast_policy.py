"""R6831. Read paired first/last queries using historical success feedback only."""

import numpy as np
import rtm_repair_contrast_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6831, "policy")


def difference(a, both=True):
    if a.shape[1:3] != (2, 2) or not np.isfinite(a).all():
        raise ValueError("Paired roles and placements required")
    sides = (a[:, :, 0].astype(float) - a[:, :, 1]) * 0.5
    return (sides[:, 0] - sides[:, 1]) * 0.5 if both else sides[:, 0]


def project(v, y):
    a = v - v[:48].mean(0)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if a.ndim != 3 or len(a) != 96 or not (norm > 0).all() or y.shape[0] != 48:
        raise ValueError("Missing or degenerate layer")
    a = (a / norm).reshape(96, -1) / np.sqrt(a.shape[1])
    x = a[:48]
    weights = np.linalg.solve(np.eye(48) + x @ x.T, y)
    return (a[48:] @ x.T) @ weights


def read(run, p, groups, index, lexical):
    if (
        groups.shape != (12, 4)
        or not np.array_equal(np.sort(groups.ravel()), np.arange(48))
        or not (np.diff(groups, axis=1) > 0).all()
        or p.shape != (48,)
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or index.shape != (48, 4)
    ):
        raise ValueError("Expected four sorted historical keys per group")
    hidden, logits = run["hidden"], run["logits"]
    if (
        hidden.ndim != 5
        or hidden.shape[:-1] != (96, 2, 2, 3)
        or logits.shape != (96, 2, 2, 2)
    ):
        raise ValueError("Unknown activation or logits layout")
    y = 2 * p - 1
    labels = np.empty((48, 2))
    labels[:, 0] = y
    labels[groups, 1] = np.roll(y[groups], 1, axis=1)
    diff = difference(hidden)
    a = project(diff[:, :2], labels)
    single = project(difference(hidden, False)[:, :2], y)
    late = project(diff[:, 2:], y)
    z = np.stack((a[:, 0], single, late, a[:, 1]))
    out = difference(logits[48:])
    f = out[:, 0] - out[:, 1]
    keys = p[index]
    values = np.vstack((z, np.tanh(f / 2)))
    raw = 4 * values[..., None] * (2 * keys - 1)
    w = np.exp(raw - raw.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    match = (w * keys).sum(-1)
    r = np.vstack(
        (
            match[:4],
            np.clip((1 + z[0]) / 2, 0, 1),
            np.exp(-np.logaddexp(0, -f)),
            match[4],
            (lexical * keys).sum(1),
            keys.mean(1),
            np.full(48, 0.5),
        )
    )
    return {"z": z, "weight": w[:4], "outputWeight": w[4], "probability": r, "f": f}


def predict(data, runs):
    rows = [
        read(run, data["p"][i], data["groups"], data["index"], data["lexical"])
        for i, run in enumerate(runs)
    ]
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    x, y = np.moveaxis(data["history"].sum(-1), -1, 0)
    p = out["probability"][..., None, None, None]
    m = p * x - (1 - p) * y
    out["choice"] = (m > 1e-12).astype(np.int8) - (m < -1e-12)
    return out


def report():
    data = io.load(src.DEST, PINS[6828])
    packet = [
        io.load(src.file(i, name), PINS[i]) for i, name in enumerate(src.MODELS, 6829)
    ]
    return {
        "run": 6831,
        "registration": REG,
        "sources": [PINS[n] for n in (6828, 6829, 6830)],
        "readers": src.READERS,
        "models": src.MODELS,
        "layout": "Ridge predictions by model, regression and request, weight adds historical key. Final output contrasts f and their retrieval weights. Probability by model, reader and request, choice adds damage, population and path. No paired targets or true historical priorities.",
    }, predict(data, packet)


if __name__ == "__main__":
    io.save(DEST, *report())
