"""R6400. Lock inspection policies before any new intervention or target call."""

import json

import numpy as np
import rtm_repair_focus_data as data
import rtm_repair_focus_run as run
import rtm_repair_transfer_separate as separate

io = data.io
PINS = data.PINS
channel = separate.channel
CONTROL_REG = "16af2104d66c4c210cecb615655127fdb3ab1cb7"
DEST = data.file(6400, "policy")
MODELS = ("qwen", "gemma")
HEADS = (
    "post",
    "change",
    "dropBaseFeature",
    "legacyPost",
    "legacyGain",
    "off",
    "raw",
    "subtract",
    "contrast",
    "sum",
    "ridge",
    "linear",
    "tanh",
    "pureEpisode",
    "pureRelation",
)
ARMS = (*HEADS, "episode", "relation", "trust80")
HEAD = np.array([*range(len(HEADS)), 0, 0, 0])
PART = np.array([*[0] * len(HEADS), 1, 2, 3])
EXT = slice(6, 13)
MATCH = slice(13, 15)


def scores(a, v, t, u):
    base = u["base"]
    original = np.broadcast_to(base[None, :, None], u["margin"][:, 0].shape)
    post, change, no_base, legacy = u["margin"].swapaxes(0, 1)
    features = u["features"]
    scaled = features / u["scale"]
    error, coef, ridge = separate.ridge(a, t, u)
    text = np.stack(
        [
            base,
            features[..., 0].mean(1),
            features[..., 1].mean(1),
            scaled[..., :2].sum(-1).mean(1),
            ridge,
        ]
    )
    direction = v["part"].sum(-1)
    rational = v["fraction"]
    zero = rational[:, 0] * rational[:, 3] + rational[:, 1] * rational[:, 2] == 0
    direction[zero] = 0
    direct = text[..., None] * direction
    # Use precisely one final layer read per new ticket in either pure control.
    pure = separate.pure_indices(v["part"])
    prior = np.take(post, pure, axis=-1).swapaxes(-1, -2)
    values = np.concatenate(
        [
            np.stack(
                [post, change - original, no_base, legacy, legacy - original, original],
                axis=1,
            ),
            np.stack([direct, direct]),
            u["external"],
            prior[..., None] * direction,
        ],
        axis=1,
    )
    if (
        values.shape != (2, len(HEADS), 48, len(direction))
        or not np.isfinite(values).all()
    ):
        raise ArithmeticError("Invalid policy")
    return {
        "choice": np.sign(values).astype(np.int8),
        "ridgeError": error,
        "coef": coef,
        "text": text,
        "pure": prior,
        "index": pure,
    }


def report():
    a = io.load(data.DEST, PINS[6394])
    v = io.load(channel.DEST, PINS[6383])
    rows = []
    for j, name in enumerate(MODELS):
        path = data.file(6398 + j, "apply-" + name)
        u = io.load(path, PINS[6398 + j])
        t = io.load(
            separate.policy.prior.file(6369 + j, "apply-" + name), PINS[6369 + j]
        )
        meta = json.loads(path.read_text())
        if (
            tuple(d["seed"] for d in meta["details"]) != run.SEEDS
            or tuple(meta["reads"]) != run.READS
        ):
            raise ValueError("Seed or order mismatch")
        for d in meta["details"]:
            if (
                d["gap"] > 0.001
                or d["ratio"] > 0.10001
                or d["live"][0] != 24
                or d["live"][1] > 0.001
            ):
                raise ValueError("Model check failed")
        if (
            u["ordinary_flipCount"][:, 1].any()
            or u["ordinary_maxLogit"][:, 1].max() > 0.001
            or np.min(u["repair"]) <= 0
        ):
            raise ValueError("Interference or repair")
        rows.append(scores(a, v, t, u))
    return {
        "run": 6400,
        "registration": data.REG,
        "controls": CONTROL_REG,
        "sources": [PINS[k] for k in (6369, 6370, 6383, 6394, 6398, 6399)],
        "models": MODELS,
        "heads": HEADS,
        "arms": ARMS,
        "layout": "Signed operation choice by model, seed, head, ticket and channel. Positive is operation zero. Use half credit for ties. Each branch reads one precommitted choice. Pure controls read one frozen channel before combining externally.",
    }, {
        "head": HEAD,
        "part": PART,
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
