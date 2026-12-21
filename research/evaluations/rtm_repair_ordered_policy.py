"""R6451. Lock all internal, fixed-input and unrestricted external signs."""

import json

import numpy as np
import rtm_repair_ordered_sample as sample
import rtm_repair_transfer_separate as separate

PINS = sample.PINS
io = sample.io
data = sample.data
DEST = data.file(6451, "policy")
MODELS = ("qwen", "gemma")
TEXT = ("raw", "subtract", "contrast", "sum", "ridge")
DIRECT = TEXT + tuple("centered-" + t for t in TEXT)
PURE = ("pureEpisode", "pureRelation")
HEADS = (
    ("post", "off", "swapped", "noFocus", "linear", "tanh")
    + DIRECT
    + tuple("soft-" + t for t in DIRECT)
    + PURE
    + tuple("soft-" + t for t in PURE)
)
EXT = slice(3, 26)
MATCH = slice(26, 30)


def combine(q, xy):
    return q[..., None] * xy[:, 0] - (1 - q[..., None]) * xy[:, 1]


def read(text, xy):
    return [
        combine((1 + np.sign(text)) / 2, xy),
        combine(1 / (1 + np.exp(-text.clip(-60, 60))), xy),
    ]


def design(features, scale):
    x = (features / scale).clip(-3, 3)
    return np.column_stack([np.ones(len(x)), x.reshape(len(x), 12)])


def fit(u, labels, family):
    x = design(u["devFeatures"], u["scale"])
    y = 1.0 - 2 * labels
    error = []
    for reg in separate.GRID:
        residual = np.zeros(len(y))
        for k in np.unique(family):
            test = family == k
            residual[test] = x[test] @ separate.fit(x[~test], y[~test], reg) - y[test]
        error.append(residual @ residual / len(y))
    return np.array(error), separate.fit(x, y, separate.GRID[np.argmin(error)])


def readers(u, n, family, coef):
    def text(f, b):
        scaled = f / u["scale"]
        return np.stack(
            [
                b,
                f[..., 0].mean(1),
                f[..., 1].mean(1),
                scaled[..., :2].sum(-1).mean(1),
                design(f, u["scale"]) @ coef,
            ]
        )

    raw = text(u["features"], u["base"])
    neutral = text(n["neutralFeatures"], n["neutralBase"])[:, family]
    return np.concatenate([raw, raw - neutral])


def decisions(u, text, xy):
    external = np.concatenate(read(text, xy), axis=0)
    pure = np.concatenate(read(u["pure"].swapaxes(1, 2), xy), axis=1)
    margin = u["margin"].swapaxes(1, 2)
    target = margin[:, 0:1].shape
    off = np.broadcast_to(u["base"][None, None, :, None], target)
    no_focus = np.broadcast_to(0.5 * (xy[:, 0] - xy[:, 1]), target)
    all_scores = np.concatenate(
        [
            margin[:, 0:1],
            off,
            margin[:, 1:2],
            no_focus,
            u["external"],
            np.stack([external, external]),
            pure,
        ],
        axis=1,
    )
    if not np.isfinite(all_scores).all() or all_scores.shape != (
        2,
        len(HEADS),
        48,
        4096,
    ):
        raise ValueError("Invalid head")
    return np.sign(all_scores).astype(np.int8)


def report():
    new = io.load(data.DEST, PINS[6445])
    old = io.load(data.base.DEST, PINS[6394])
    pri = io.load(data.prior_data.DEST, PINS[6428])
    family = np.r_[old["dev_family"], pri["family"] + 1 + max(old["dev_family"])]
    z = io.load(sample.DEST, PINS[6448])
    v = io.load(sample.source.previous.score.channel.DEST, PINS[6412])
    xy = v["part"][z["eval"].reshape(-1, 2)].sum(-1)
    rows = []
    for j, name in enumerate(MODELS):
        path = data.file(6449 + j, "apply-" + name)
        meta = json.loads(path.read_text())
        if tuple(c["seed"] for c in meta["details"]) != sample.SEEDS:
            raise ValueError("Seed mismatch")
        u = io.load(path, PINS[6449 + j])
        n = io.load(data.prior_data.file(6431 + j, "apply-" + name), PINS[6431 + j])
        err, coef = fit(u, z["labels"], family)
        text = readers(u, n, new["family"], coef)
        choice = decisions(u, text, xy)
        rows.append({"error": err, "coef": coef, "text": text, "choice": choice})
    return {
        "run": 6451,
        "registration": data.REG,
        "sources": [
            PINS[k] for k in (6394, 6412, 6428, 6431, 6432, 6445, 6448, 6449, 6450)
        ],
        "models": MODELS,
        "heads": HEADS,
        "grid": separate.GRID.tolist(),
        "layout": "Signs by model, seed, reader, new ticket and sample row. A tied hard route uses the sign of the equally weighted posterior. Soft routes apply sigmoid to the same score. Neutral features are cached for the same six tools.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
