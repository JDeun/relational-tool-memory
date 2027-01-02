"""R6469. Freeze internal, relevance-ablated, old and direct predictions."""

import json

import numpy as np
import rtm_repair_ordered_policy as prior
import rtm_repair_routing_sample as sample

io = sample.io
PINS = sample.PINS
data = sample.data
MODELS = prior.MODELS
GATES = (
    "routeHard",
    "routeClip",
    "routeHalf",
    "routeTanh",
    "routeDouble",
    "routeBlend",
)
EXTRA = ("oldLinear", "oldTanh", *GATES)
HEADS = (
    "post",
    "off",
    "original",
    *prior.HEADS[3:26],
    *EXTRA,
    *prior.HEADS[26:],
    *("old-" + k for k in prior.HEADS[26:]),
    "blank",
)
EXT = slice(3, 34)
MATCH = slice(34, 42)
BLANK = 42
DEST = data.file(6469, "policy")


def probabilities(z, centered):
    z = z.clip(-3, 3)
    q = (1 + z.clip(-1, 1)) / 2
    c = 1 / (1 + np.exp(-centered.clip(-60, 60)))
    return np.stack(
        [
            (1 + np.sign(z)) / 2,
            q,
            (1 + np.tanh(z * 0.5)) / 2,
            (1 + np.tanh(z)) / 2,
            (1 + np.tanh(2 * z)) / 2,
            (q + c) / 2,
        ]
    )


def heads(u, text, xy):
    if prior.DIRECT[8] != "centered-sum":
        raise ValueError("Unexpected text ordering")
    x = prior.decisions(u, text, xy)
    probs = probabilities(u["gate"], text[8])
    blend = prior.combine(probs, xy)
    old_pure = u["old_pure"].swapaxes(1, 2)
    fixed = np.concatenate(prior.read(old_pure, xy), 1)
    bank = [
        u["old_margin"].swapaxes(1, 2),
        u["old_external"],
        np.stack([blend, blend]),
        fixed,
    ]
    if not all(np.isfinite(row).all() for row in bank):
        raise ValueError("Invalid comparator")
    old, base, direct, pure = [np.sign(row).astype(np.int8) for row in bank]
    choice = np.concatenate(
        [x[:, :2], old, x[:, 3:26], base, direct, x[:, 26:], pure, x[:, 2:3]], axis=1
    )
    if choice.shape != (2, len(HEADS), 48, 4096) or HEADS[BLANK] != "blank":
        raise ValueError("Invalid shape")
    return choice, probs


def report():
    a = io.load(data.DEST, PINS[6462])
    z = io.load(sample.DEST, PINS[6466])
    v = io.load(sample.source.previous.score.channel.DEST, PINS[6412])
    previous = io.load(prior.DEST, PINS[6451])
    xy = v["part"][z["eval"].reshape(-1, 2)].sum(-1)
    rows = []
    for j, name in enumerate(MODELS):
        path = data.file(6467 + j, "apply-" + name)
        meta = json.loads(path.read_text())
        if any(
            tuple(c["seed"] for c in meta[k]) != sample.SEEDS
            for k in ("details", "original")
        ):
            raise ValueError("Seed mismatch")
        u = io.load(path, PINS[6467 + j])
        n = io.load(data.prior_data.file(6431 + j, "apply-" + name), PINS[6431 + j])
        text = prior.readers(u, n, a["family"], previous["coef"][j])
        choice, q = heads(u, text, xy)
        rows.append({"choice": choice, "prob": q, "text": text, "gate": u["gate"]})
    return {
        "run": 6469,
        "registration": data.REG,
        "sources": [PINS[k] for k in (6412, 6431, 6432, 6451, 6462, 6466, 6467, 6468)],
        "models": MODELS,
        "heads": HEADS,
        "routes": GATES,
        "layout": "Signs by model, seed, reader, new ticket, evaluation pair. External indices 3 through 33. Fixed positive comparisons 34 through 41. Blank removes only the two added relevance coordinates per channel.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
