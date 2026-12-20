"""R6289. Freeze the eight inspection methods before reading new outcomes."""

import json

import numpy as np
import rtm_repair_center_calibrate as cal
import rtm_repair_stream_train as train

data = cal.data
io = data.io
PINS = cal.PINS
DEST = data.file(6289, "policy")
ARMS = (
    "internalCentered",
    "internal",
    "off",
    "directRaw",
    "directSubtract",
    "directFitted",
    "directLinear",
    "directCentered",
)
margin = cal.policy.margin


def predict(name, family, c, raw_state, applied, trust):
    def old(key):
        return c[name + "_" + key]

    raw = margin(raw_state["logits"].astype(float).reshape(48, 2, 2))
    base = margin(applied["base"].astype(float))
    centered = base[:, 0]
    change = margin(applied["logits"].astype(float)) - base[..., None, None]
    signs = old("sign")[family]
    w = trust[:, None, None, :]
    mix = signs[None, :, :, 0, None] * w + signs[None, :, :, 1, None] * (1 - w)
    bias = margin(old("logits").astype(float)).mean((1, 2))[family]
    new = raw_state["mlpInput"].astype(float).reshape(48, 2, -1).mean(1)
    past = old("mlpInput").astype(float)[family].mean(3)
    delta = past[:, :, 0] - past[:, :, 1]
    projection = np.tanh(
        2 * ((new[:, None] - past.mean(2)) * delta).sum(-1) / (delta**2).sum(-1)
    )
    features = np.column_stack([raw, bias, projection])
    linear = np.column_stack(
        [np.ones(len(raw)), (features - old("mu")) / old("sd")]
    ) @ old("w")
    decisions = [
        centered,
        raw,
        raw,
        raw,
        raw - bias,
        raw - old("lambda") * bias,
        linear,
        centered,
    ]
    semantic = np.stack(np.broadcast_arrays(*decisions), 1)
    scores = semantic[:, :, :, None, None] * mix[:, None]
    scores[:, :2] = change
    scores[:, 2] = raw[:, None, None]
    if scores.shape != (2, 8, 48, 4, 64) or not np.isfinite(scores).all():
        raise ValueError("Invalid policy")
    return scores, semantic, features


def report():
    inp = io.load(data.DEST, PINS[6283])
    c = io.load(cal.DEST, PINS[6286])
    trust = io.load(train.DEST, PINS[6274])["probability"][:, 0]
    rows = []
    for i, name in enumerate(cal.policy.NAMES):
        x = io.load(data.file(6284 + i, name), PINS[6284 + i])
        path = data.file(6287 + i, "apply-" + name)
        v = io.load(path, PINS[6287 + i])
        meta = json.loads(path.read_text())
        if (
            meta["generalGap"] > 0.001
            or meta["residualRatio"] > 0.10001
            or [r["seed"] for r in meta["details"]] != [627103, 627104]
            or any(
                r["live"][0] != 24 or max(r["off"], r["live"][1]) > 0.001
                for r in meta["details"]
            )
        ):
            raise ValueError("Integrity check failed")
        rows.append(predict(name, inp["family"], c, x, v, trust))
    scores, semantic, features = map(np.stack, zip(*rows, strict=True))
    return {
        "run": 6289,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6274, *range(6283, 6289))],
        "models": cal.policy.NAMES,
        "arms": ARMS,
        "layout": "Model, seed, arm, notice, linkage and history. Negative chooses the second operation. Semantic margins omit the final two axes. Features use one raw and one past margin plus two similarities per model and notice.",
    }, {
        "scores": scores,
        "choice": (scores < 0).astype(np.int8),
        "semantic": semantic,
        "features": features,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
