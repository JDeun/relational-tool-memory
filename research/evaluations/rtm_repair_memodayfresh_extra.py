"""R8689. Retain fitted parameters and receipts but no encoded test records."""

import numpy as np
import rtm_repair_memodayfresh_data as data


def fit(train, swap, y):
    x = train.astype(np.float64)
    center = x.mean(axis=1, keepdims=True)
    x = x - center
    unit = x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-30)
    delta = np.concatenate(unit - unit[:, swap, :], axis=1)
    delta /= np.linalg.norm(delta, axis=-1, keepdims=True).clip(min=1e-30)
    weight = delta.T @ np.linalg.solve(delta @ delta.T + 0.01 * np.eye(len(delta)), y)
    return center, weight


def report():
    ep = data.prior.read(8682)
    x = data.read(8688)
    y = ep["trainY"][:, 1]
    out = {
        k: ep[k]
        for k in (
            "histFlags",
            "histDates",
            "histDay",
            "current",
            "base",
            "newProbe",
            "dates",
        )
    }
    for i, name in enumerate(data.MODELS):
        raw = data.prior.read(8683 + i)
        center, weight = fit(raw["train"], x["trainSwap"], y)
        out[name + "_center"] = center
        out[name + "_weight"] = weight
        out[name + "_w"] = raw["w"][0]
        out[name + "_writer"] = ep[name + "_internal_v"][0]
    return {
        "run": 8689,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8682, 8683, 8684, 8688)],
        "layout": "Three receipts per query, frozen first-seed writes and training-only difference regression. No test answer or historical predictions.",
    }, {**out, "y": y}


if __name__ == "__main__":
    data.io.save(data.file(8689, "extra"), *report())
