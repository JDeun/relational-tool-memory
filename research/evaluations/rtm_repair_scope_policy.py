"""R6298. Commit one inspection for each possible history before joining the key."""

import json

import numpy as np
import rtm_repair_center_policy as previous
import rtm_repair_scope_control as control
import rtm_repair_scope_data as data
import rtm_repair_scope_run as run

io = data.io
PINS = previous.PINS
NAMES = previous.cal.policy.NAMES
ARMS = (
    *run.ARMS,
    "off",
    "directFocus",
    "directDifference",
    "directProjected",
    "directFull",
    "logistic",
    "ridge",
)
DEST = data.file(6298, "policy")
margin = previous.margin


def predict(a, v, u, trust, sign):
    hidden = v["middle"][:384].reshape(96, 2, 2, -1)
    frozen = margin(v["logits"][:384].astype(float).reshape(96, 2, 2, 2))
    geometry = run.geometry(a, v)
    for key, val in geometry.items():
        np.testing.assert_allclose(u[key], val, rtol=1e-6, atol=1e-6)
    features = np.column_stack((frozen, u["dot"]))
    controls = control.fit(features, hidden, a["train"])
    base = margin(u["base"])
    gain = margin(u["logits"]) - base[..., None, None]
    raw, excluded = frozen[48:].T
    common = np.stack(
        [
            raw,
            raw,
            raw - excluded,
            base[0, 0],
            base[0, 2],
            controls["logistic"],
            controls["ridge"],
        ]
    )
    semantic = np.concatenate([base, np.broadcast_to(common, (2, 7, 48))], 1)
    # Take the unmodified report from the original forward pass for both
    # the no-intervention baseline and the original-style topic comparison.
    semantic[:, 1] = raw
    w = trust[:, None, None, :]
    mix = sign[None, :, :, 0, None] * w + sign[None, :, :, 1, None] * (1 - w)
    scores = semantic[..., None, None] * mix[:, None]
    scores[:, :3] = gain
    scores[:, 3] = raw[:, None, None]
    if scores.shape != (2, 10, 48, 4, 64) or not np.isfinite(scores).all():
        raise ValueError("Invalid actions")
    return {"scores": scores, "semantic": semantic, "features": features, **controls}


def load_model(i, name):
    v = io.load(data.file(6294 + i, name), PINS[6294 + i])
    path = data.file(6296 + i, "apply-" + name)
    u = io.load(path, PINS[6296 + i])
    m = json.loads(path.read_text())
    if m["generalGap"] > 0.001 or u["ratios"].max() > 0.10001 or len(m["details"]) != 6:
        raise ValueError("Model control")
    for j, row in enumerate(m["details"]):
        if (
            (row["arm"], row["seed"]) != (j % 3, 627103 + j // 3)
            or row["gap"] > 0.001
            or row["ratio"] > 0.10001
        ):
            raise ValueError("MLP checks")
        if j % 3 == 0 and (row["live"][0] != 24 or row["live"][1] > 0.001):
            raise ValueError("Live checks")
    return v, u


def report():
    a = io.load(data.DEST, PINS[6293])
    train = io.load(previous.train.DEST, PINS[6274])
    c = io.load(previous.cal.DEST, PINS[6286])
    family = a["family"][48:] - 6
    parts = []
    for i, name in enumerate(NAMES):
        v, u = load_model(i, name)
        parts.append(
            predict(a, v, u, train["probability"][:, 0], c[name + "_sign"][family])
        )
    fields = ("scores", "semantic", "features", "logistic", "ridge")
    output = {k: np.stack([r[k] for r in parts]) for k in fields}
    output["choice"] = (output["scores"] < 0).astype(np.int8)
    for i, name in enumerate(NAMES):
        output.update(
            {name + "_" + k: v for k, v in parts[i].items() if k not in fields}
        )
    return {
        "run": 6298,
        "registration": data.REG,
        "lock": run.LOCK,
        "models": NAMES,
        "arms": ARMS,
        "sources": [PINS[i] for i in (6274, 6286, *range(6293, 6298))],
        "layout": "Choice and signed score by model, seed, method, held ticket, linkage and history. Negative selects operation 1. Semantic scores precede linkage and trust. Features are two question margins plus three order-aligned projections. No held topic labels.",
    }, output


if __name__ == "__main__":
    io.save(DEST, *report())
