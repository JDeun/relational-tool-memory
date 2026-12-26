"""R6483. Freeze gates from new bilingual questions without evaluation intent labels."""

import json

import numpy as np
import rtm_repair_intent_data as data
import rtm_repair_routing_probe as probe

PINS = data.PINS
io = data.io
DEST = data.file(6483, "policy")
GATES = ("joint", *probe.FIELDS, "contrast", "text", "always", "never", "conservative")
N = 96
TEST = slice(96, 192)
GEN = slice(192, None)


def center(parts, mask):
    return probe.unit(
        np.concatenate([probe.unit(x - x[mask].mean(0)) for x in parts], axis=1)
    )


def trigrams(text):
    grams = []
    for pair in text:
        # Prevent spurious trigrams across the boundary of two prompt variants.
        grams.append(
            [
                q[i : i + 3]
                for s in pair
                for q in [str(s).lower()]
                for i in range(len(q) - 2)
            ]
        )
    lookup = {g: i for i, g in enumerate(sorted({g for row in grams[:N] for g in row}))}
    x = np.zeros((len(grams), len(lookup)))
    for i, row in enumerate(grams):
        for key in row:
            if key in lookup:
                x[i, lookup[key]] += 1
        x[i] /= max(len(row), 1)
    return x


def fitparts(parts, labels, keep):
    x = center(parts, np.nonzero(keep)[0])
    coef = probe.fit(x[:N][keep], labels[keep])
    return probe.predict(x, coef), coef


def cutoff(parts, labels, fold):
    oof = np.empty(len(fold))
    for k in np.unique(fold):
        held = fold == k
        oof[held] = fitparts(parts, labels, ~held)[0][:N][held]
    return max(0.0, oof[labels < 0].max()), oof


def sign(logits):
    gap = logits[..., 0].astype(float) - logits[..., 1]
    return np.sign(gap[..., 0] - gap[..., 1]).astype(np.int8)


def read(j, name):
    paths = (
        data.file(6481 + j, name),
        data.previous.prior_data.file(6429 + j, name),
        data.previous.file(6463 + j, name),
    )
    packets = [
        io.load(p, PINS[k + j]) for p, k in zip(paths, (6481, 6429, 6463), strict=True)
    ]
    meta = [json.loads(p.read_text()) for p in paths]
    if any(
        any(m[k] != meta[0][k] for k in ("revision", "question", "depth", "blocks"))
        for m in meta
    ):
        raise ValueError("Mismatch between models or display tokens")
    return packets


def get_features(curr, dev, test, a):
    parts = []
    contrast = []
    for key in probe.FIELDS:
        q = (
            np.concatenate([curr[key], test[key][-48:]])
            .astype(float)
            .reshape(216, 2, -1)
        )
        ref = np.concatenate(
            [
                d[key][:96].reshape(48, 2, -1)[ix]
                for d, ix in ((dev, a["train_index"]), (test, a["index"]))
            ]
        )
        parts.append(q)
        contrast.append((q[:192] - ref).mean(1))
    return parts, contrast


def predict(a, grams, j, name):
    cur, dev, test = read(j, name)
    by_order, contrast = get_features(cur, dev, test, a)
    main = [z.mean(1) for z in by_order]
    keep = np.ones(N, bool)
    labels = a["train_target"].astype(float)

    def fit(parts):
        return fitparts(parts, labels, keep)[0]

    raw, coef = fitparts(main, labels, keep)
    threshold, oof = cutoff(main, labels, a["train_pair"])
    order_scores = np.stack([fit([z[:, k] for z in by_order]) for k in (0, 1)])
    np.testing.assert_array_equal(main[0], by_order[0][:, ::-1].mean(1))
    # No canonical ticket exists for general prompts. This control is ineligible there.
    alt = np.r_[fit(contrast), np.zeros(24)]
    values = np.stack(
        [
            raw,
            *[fit([z]) for z in main],
            alt,
            fit([grams]),
            np.ones_like(raw),
            -np.ones_like(raw),
            raw - threshold,
        ]
    )
    if not np.isfinite(values).all():
        raise ValueError("Non-finite read")
    off = sign(cur["logits"].reshape(-1, 2, 2)[TEST])
    return {
        "scores": values[:, N:],
        "open": values[:, N:] > 0,
        "oof": oof,
        "cutoff": threshold,
        "off": off,
        "singleOrder": order_scores[:, N:],
        "ordinary": sign(test["logits"][-48:].reshape(-1, 2, 2)),
    }, coef


def report():
    a = io.load(data.DEST, PINS[6480])
    standard = io.load(data.previous.DEST, PINS[6462])
    grams = trigrams(np.concatenate([a["train_text"], a["text"], standard["ordinary"]]))
    rows = []
    extra = {}
    for j, name in enumerate(probe.MODELS):
        row, w = predict(a, grams, j, name)
        rows.append(row)
        extra["coef_" + name] = w
    return {
        "run": 6483,
        "registration": data.REG,
        "sources": [PINS[k] for k in (6429, 6430, 6462, 6463, 6464, 6480, 6481, 6482)],
        "gates": GATES,
        "ridge": probe.RIDGE,
        "layout": "Model by gate by 96 shuffled held and 24 general questions. Contrast has no general counterpart, padded inactive, never scored there. Off signs correspond only to 96 held questions. OOF on complete training question pairs.",
    }, {**{k: np.stack([x[k] for x in rows]) for k in rows[0]}, **extra}


if __name__ == "__main__":
    io.save(DEST, *report())
