"""Training-only screen for question-weighted relation features. No new inference."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_data as source
from rtm_repair_memodaydory_fit import solve

REG = "a1b17b18fc983a8c085800a4a5e233b4966acd38"
TRAIN = "f2e3fcaf8bdff7f22bed2c4fcfa138a341298513b3429afc7fbe4c039f1bff85"
PATHS = ("directX", "directZ", "rtm")
MODES = ("plain", "common", "question")
OLD = io.ROOT / "rtm-dory2-cpu-dev-9790f9049"


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-12)


def transform(x, use, mode):
    if (
        x.ndim != 2
        or len(x) != 16
        or x.shape[1] % 2 != 1
        or x.shape[1] < 3
        or not np.isfinite(x).all()
        or not (x[:, -1] == 1).all()
        or use.shape != (16,)
        or use.dtype != bool
        or use.sum() != 12
        or (use[::2] != use[1::2]).any()
    ):
        raise ValueError("Expected twelve training rows in six complete pairs")
    if mode not in MODES:
        raise ValueError("Unknown relation transform")
    out = x.astype(np.float64, copy=True)
    if mode == "plain":
        return out
    d = out.shape[1] // 2
    q = unit(out[::2, :d] + out[1::2, :d])
    if mode == "common":
        q = unit(q[use[::2]].sum(axis=0, keepdims=True))
    else:
        q = np.repeat(q, 2, axis=0)
    out[:, d:-1] = unit(out[:, d:-1] * (1 + np.sqrt(d) * abs(q)))
    return out


def predict(train, y):
    if y.shape != (16,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary training labels")
    result = np.full((2, 3, 3, 16), np.nan)
    for ctx in range(4):
        use = np.arange(16) // 4 != ctx
        # No target from the omitted context enters this training fold.
        for k in range(2):
            base = train["base"][k].astype(np.float64)
            residual = 4 * y[use].astype(np.float64) - 2 - base[use]
            jac = train["pre"][k].astype(np.float64)
            for a, path in enumerate(PATHS):
                g = jac[use] if path == "rtm" else None
                features = train["z" if path == "directZ" else "x"][k]
                for j, mode in enumerate(MODES):
                    x = transform(features, use, mode)
                    w, basis, _ = solve(x[use], residual, g)
                    direction = jac[~use] @ basis.T if g is not None else 1.0
                    result[k, a, j, ~use] = base[~use] + (
                        (x[~use] @ w) * direction
                    ).sum(1)
    if not np.isfinite(result).all():
        raise ValueError("Incomplete held-context margins")
    return result


def inputs():
    meta = source.file(9749, "data")
    if (
        io.sha(meta) != source.PINS[9749]
        or io.sha(meta.with_suffix(".npz")) != json.loads(meta.read_text())["raw"]
        or io.sha(OLD / "fit.npz") != TRAIN
    ):
        raise ValueError("Different training records")
    indices = np.array(
        [(4 * j + 2 * (j % 2) + j // 2) * 8 + i for j in range(4) for i in range(4)]
    )
    with np.load(meta.with_suffix(".npz")) as panel:
        y = panel["y"][indices]
    with np.load(OLD / "fit.npz") as f:
        train = {k: f[k] for k in ("x", "z", "pre", "base")}
    return train, y


def freeze(folder):
    scores = predict(*inputs())
    io.save(
        folder / "weight.json",
        {
            "registration": REG,
            "sources": [TRAIN, source.PINS[9749]],
            "paths": PATHS,
            "modes": MODES,
            "layout": "Training-only proxy. Loop, path, transform, held row. RTM margins are first-order before clipping.",
        },
        {"scores": scores},
    )


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
