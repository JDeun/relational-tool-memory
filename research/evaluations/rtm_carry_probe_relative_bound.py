"""R1880. Maximum benefit from interpolating between update and fault-mass protection."""

import json

import numpy as np
import rtm_carry_probe_relative as study
import torch

LOCK = "1e1d4769fac778e6eac3fa9c80d979cd0b898a6294ca4c532c37fec1fd38c60e"


def average(x):
    return 0.9 * x[0] + 0.1 * x[1]


def bounds(p, q, b, y):
    assert np.isin(y, [0, 1]).all()
    d = q - p
    norm = average(d * d)
    coef = average(d * (y - p))
    z = np.divide(coef, norm, out=np.zeros_like(coef), where=norm > 0).clip(0, 1)

    def best(t):
        return (b - t) ** 2 - np.minimum((p - t) ** 2, (q - t) ** 2)

    shared = average((b - y) ** 2 - (p + z * d - y) ** 2)
    free = average(best(y))
    arbitrary = average(np.maximum(best(0.0), best(1.0)))
    assert (shared <= free + 1e-12).all() and (free <= arbitrary + 1e-12).all()
    assert (shared >= average((b - y) ** 2 - (p - y) ** 2) - 1e-12).all()
    return np.stack([shared, free, arbitrary])


def report():
    assert study.prev.b.decoder.sha256_file(study.PATH) == LOCK
    with np.load(study.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == study.NAMES
        later = f["lag"] > 0
        pred = dict(
            zip(
                study.NAMES,
                f["p"].reshape(2, len(study.NAMES), 3, 128, 64).swapaxes(0, 1),
                strict=True,
            )
        )
    y = study.prev.direct.load()[3]
    rows = {}
    for k in ("update", "keep", "fixed"):
        out = bounds(pred["update"], pred["mass"], pred[k], y)
        np.testing.assert_array_less(
            average((pred[k] - y) ** 2 - (pred["relative"] - y) ** 2), out[0] + 1e-11
        )
        rows[k] = {
            name: {
                "panels": ((v * later).sum((1, 2)) / later.sum((1, 2))).tolist(),
                "pooled": float(v[later].mean()),
            }
            for name, v in zip(("shared", "free", "arbitraryLabels"), out, strict=True)
        }
    return {
        "run": 1880,
        "source": LOCK,
        "newTargets": 0,
        "hindsight": True,
        "results": rows,
        "predictionMet": min(rows["keep"]["free"]["panels"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
