"""R6371. Freeze first choices without access to any answer for the new contexts."""

import json

import numpy as np
import rtm_repair_cause_observe as observe
import rtm_repair_cause_run as run
from rtm_repair_offset_policy import margin

plan = observe.plan
data = plan.data
PINS = plan.PINS
io = plan.io
file = data.file
DEST = file(6371, "policy")
NAMES = ("qwen", "gemma")
DIRECT = ("raw", "subtract", "contrast", "sum", "linear", "tanh")
ARMS = (
    *run.ARMS,
    "off",
    *("same-" + k for k in DIRECT),
    *("exact-" + k for k in DIRECT),
)
EXTERNAL = tuple(range(6, len(ARMS)))


def models(i, name):
    raw = io.load(data.file(6365 + i, name), PINS[6365 + i])
    path = file(6369 + i, "apply-" + name)
    u = io.load(path, PINS[6369 + i])
    meta = json.loads(path.read_text())
    if tuple(m["seed"] for m in meta["details"]) != run.SEEDS:
        raise ValueError("Seeds")
    for m in meta["details"]:
        if (
            m["gap"] > 0.001
            or m["ratio"] > 0.10001
            or m["live"][0] != 24
            or m["live"][1] > 0.001
        ):
            raise ValueError("Inexact model replay")
    if (
        u["ordinary_flipCount"][:, 1].any()
        or u["ordinary_maxLogit"][:, 1].max() > 0.001
    ):
        raise ValueError("General control failed")
    return raw, u


def heads(u, features):
    rows = []
    for j in range(2):

        def linear(x, k, j=j):
            return x @ u[f"ext{k}weight"][j].T + u[f"ext{k}bias"][j]

        x = features[j].reshape(-1, 12).astype(np.float32)
        y = linear(x, "0_")
        t = linear(np.tanh(linear(x, "1_0.")), "1_2.")
        rows.append(np.stack([y, t]).reshape(2, 48, 4, 64))
    return np.stack(rows)


def combine(a, z, u, v):
    current = margin(v["logits"][:96].astype(float).reshape(48, 2, 2))
    internal = margin(u["logits"]) - current[:, None, None]
    off = np.broadcast_to(current[:, None, None], internal[:, 0].shape)
    x = u["features"]
    scaled = x / u["scale"]
    start = x[..., 0].mean(-1)
    contrast = x[..., 1].mean(-1)
    joint = scaled[..., :2].sum(-1).mean(-1)
    base = np.stack([current, start, contrast, joint])
    blocks = [internal, off[:, None]]
    index = a["family"][:, None, None] * 256 + np.arange(256).reshape(4, 64)
    for i in range(2):
        channels = z["channels"][[0, 1] if not i else [2, 2]][:, index, :2]
        direct = channels.sum(-1)[:, None] * base[None, :, :, None, None]
        feature = scaled.clip(-3, 3)[None, :, None, None] * channels[..., None]
        ext = heads(u, feature)
        if i == 0:
            np.testing.assert_allclose(ext, u["external"], atol=2e-5, rtol=0)
            ext = u["external"]
        blocks.extend([direct, ext])
    scores = np.concatenate(blocks, 1)
    if scores.shape != (2, len(ARMS), 48, 4, 64) or not np.isfinite(scores).all():
        raise ValueError("Invalid policies")
    return scores


def report():
    a = io.load(data.DEST, PINS[6364])
    z = io.load(observe.DEST, PINS[6368])
    outputs = []
    for i, name in enumerate(NAMES):
        raw, u = models(i, name)
        outputs.append(combine(a, z, u, raw))
    scores = np.stack(outputs)
    return {
        "run": 6371,
        "registration": data.REG,
        "models": NAMES,
        "arms": ARMS,
        "sources": [PINS[k] for k in (6364, 6365, 6366, 6368, 6369, 6370)],
        "layout": "Signed score and inspection by model, seed, method, report, hidden condition and draw. The same external arms see the identical intervention. The exact arms purchase their own single probe and use the direct posterior.",
    }, {"scores": scores, "choice": (scores < 0).astype(np.int8)}


if __name__ == "__main__":
    io.save(DEST, *report())
