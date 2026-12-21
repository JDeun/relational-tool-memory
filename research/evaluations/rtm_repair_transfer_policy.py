"""R6387. Freeze actions for every distinct write before joining the new ticket key."""

import json

import numpy as np
import rtm_repair_cause_policy as prior
import rtm_repair_transfer_channel as channel

PINS = channel.PINS
io = channel.io
MODELS = prior.NAMES
HEADS = ("gain", "post", "off", *prior.DIRECT)
ARMS = (*HEADS, "episode", "relation", "trust80")
HEAD = np.array([*range(len(HEADS)), 0, 0, 0])
PART = np.array([*[0] * len(HEADS), 1, 2, 3])
EXT = slice(3, 9)
DEST = channel.file(6387, "policy")


def outside(u, x):
    outputs = []
    for j in range(2):

        def linear(t, k, j=j):
            return t @ u[f"ext{k}weight"][j].T + u[f"ext{k}bias"][j]

        y = linear(x, "0_")
        h = linear(np.tanh(linear(x, "1_0.")), "1_2.")
        outputs.append(np.stack([y[..., 0], h[..., 0]]))
    return np.stack(outputs)


def scores(v, u, parts):
    raw = prior.margin(v["input_logits"][:96].astype(float).reshape(48, 2, 2))
    post = prior.margin(v["logits"])
    off = np.broadcast_to(raw[None, :, None], post.shape)
    feat = v["features"]
    scaled = feat / u["scale"]
    text = np.stack(
        [
            raw,
            feat[..., 0].mean(1),
            feat[..., 1].mean(1),
            scaled[..., :2].sum(-1).mean(1),
        ]
    )
    x = (scaled.clip(-3, 3)[:, None] * parts[None, :, :, None]).reshape(
        48, len(parts), 12
    )
    direct = text[..., None] * parts.sum(-1)
    # Prevent rounding of an exact posterior tie into a decision.
    direct[..., np.abs(parts.sum(-1)) < 1e-14] = 0
    both = np.concatenate(
        [
            np.stack([post - off, post, off], 1),
            np.stack([direct, direct]),
            outside(u, x.astype(np.float32)),
        ],
        axis=1,
    )
    if both.shape != (2, len(HEADS), 48, len(parts)) or not np.isfinite(both).all():
        raise ValueError("Choice shape")
    return both, text


def report():
    z = io.load(channel.DEST, PINS[6383])
    outputs = []
    for i, name in enumerate(MODELS):
        path = channel.file(6385 + i, name)
        v = io.load(path, PINS[6385 + i])
        u = io.load(prior.file(6369 + i, "apply-" + name), PINS[6369 + i])
        details = json.loads(path.read_text())["details"]
        if tuple(r["seed"] for r in details) != prior.run.SEEDS or any(
            r["ratio"] > 0.10001
            or r["gap"] > 0.001
            or r["live"][0] != 24
            or r["live"][1] > 0.001
            for r in details
        ):
            raise ValueError("Unsafe replay")
        if (
            v["ordinary_flipCount"][:, 1].any()
            or np.max(v["ordinary_maxLogit"][:, 1]) > 0.001
            or np.min(v["repair"]) <= 0
        ):
            raise ValueError("Control failure")
        outputs.append(scores(v, u, z["part"]))
    values, base = map(np.stack, zip(*outputs, strict=True))
    return {
        "run": 6387,
        "registration": channel.REG,
        "models": MODELS,
        "heads": HEADS,
        "arms": ARMS,
        "sources": [PINS[n] for n in (6369, 6370, 6383, 6385, 6386)],
        "layout": "Signed decisions by model, seed, head, ticket and unique write. Positive selects operation zero. Zero splits equally. Head and part map from all arms to readouts and channel variants.",
    }, {
        "score": values,
        "choice": np.sign(values).astype(np.int8),
        "base": base,
        "head": HEAD,
        "part": PART,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
