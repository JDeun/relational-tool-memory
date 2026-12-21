"""R6497. Fit intent without ticket content. Lock rereads before held grading."""

import json

import numpy as np
import rtm_repair_directive_data as data
import rtm_repair_intent_policy as base

PINS = data.PINS
io = data.io
probe = base.probe
DEST = data.file(6497, "policy")
N = 72
GATES = (
    "select",
    "first",
    "both",
    "oldFull",
    "trigram",
    "firstLogit",
    "contrastLogit",
    "always",
    "never",
)


def fit(x, y, keep):
    design = base.center(x, np.flatnonzero(keep))
    coef = probe.fit(design[: len(y)][keep], y[keep])
    return probe.predict(design, coef), coef


def predict(parts, y, fold):
    out = np.full(len(y), np.nan)
    for g in np.unique(fold):
        held = fold == g
        out[held] = fit(parts, y, ~held)[0][: len(y)][held]
    if not np.isfinite(out).all():
        raise ArithmeticError("Missing fold")
    estimate, weights = fit(parts, y, np.ones(len(y), bool))
    return estimate[len(y) :], weights, out


def train_only_grams(text):
    rows = [[(q[i : i + 3]).casefold() for i in range(len(q) - 2)] for q in text]
    vocab = sorted({gram for row in rows[:N] for gram in row})
    index = {s: i for i, s in enumerate(vocab)}
    x = np.zeros((len(rows), len(vocab)))
    for i, row in enumerate(rows):
        for g in row:
            if g in index:
                x[i, index[g]] += 1
        x[i] /= max(1, len(row))
    return x


def packet(j, name):
    path = data.file(6495 + j, name)
    old = data.old.file(6481 + j, name)
    a = io.load(path, PINS[6495 + j])
    z = io.load(old, PINS[6481 + j])
    m = json.loads(path.read_text())
    prev = json.loads(old.read_text())
    if any(m[k] != prev[k] for k in ("revision", "question", "depth", "blocks")):
        raise ValueError("Model or token mismatch")
    if a["logits"].shape != (816, 2) or np.min(a["length"]) <= 0:
        raise ValueError("Missing responses or token counts")
    return a, z


def features(a):
    views = [[], []]
    for key in probe.FIELDS:
        x = a[key][:576].astype(float).reshape(2, 144, 2, -1)
        for h in (0, 1):
            views[h].append(x[h].mean(1))
    return views


def original(a, z, coef):
    parts = []
    for key in probe.FIELDS:
        x = (
            np.concatenate([z[key][:192], a[key][576:]])
            .astype(float)
            .reshape(216, 2, -1)
            .mean(1)
        )
        parts.append(x)
    return probe.predict(base.center(parts, np.arange(96)), coef)[96:]


def score(a, z, d, coef, gram):
    x, r = features(a)
    y = d["train"].astype(float)
    f = d["fold"]
    first, w, oof = predict(x, y, f)
    # Each of the two views is a unit vector across three normalized layers.
    both, w2, oof2 = predict(x + r, y, f)
    cut = np.quantile(abs(oof), 0.25, method="linear")
    review = abs(first) <= cut
    selected = np.where(review, both, first)
    full = original(a, z, coef)
    logit = a["logits"][:576].astype(float).reshape(2, 144, 2, 2)[:, N:]
    gap = logit[..., 0] - logit[..., 1]
    pos, neg = (gap[:, :, 0] - gap[:, :, 1]) / 2
    # Translate the distinct instructions back to 96 requests. No lookup by
    # label, family, other intent, or prompt similarity is allowed here.
    ix = np.r_[d["which"], np.arange(48, 72)]
    one = np.ones(len(ix))
    scores = np.stack(
        [
            selected[ix],
            first[ix],
            both[ix],
            full,
            gram[ix],
            pos[ix],
            (pos[ix] - neg[ix]) / 2,
            one,
            -one,
        ]
    )
    if not np.isfinite(scores).all():
        raise ArithmeticError("Non-finite choices")
    cost = a["length"][:576].reshape(2, 144, 2).sum(-1)[:, N:]
    raw = a["logits"][576:].reshape(120, 2, 2)
    full_length = a["length"][576:].reshape(120, 2).sum(-1)
    return (
        {
            "scores": scores,
            "open": scores > 0,
            "cut": cut,
            "oof": np.stack([oof, oof2]),
            "review": review[ix],
            "off": base.sign(raw),
            "tokens": cost[:, ix],
            "fullTokens": full_length,
        },
        w,
        w2,
    )


def report():
    d = io.load(data.DEST, PINS[6494])
    prior = io.load(base.DEST, PINS[6483])
    gram = predict([train_only_grams(d["items"])], d["train"].astype(float), d["fold"])[
        0
    ]
    rows = []
    extra = {}
    for j, name in enumerate(probe.MODELS):
        a, z = packet(j, name)
        row, w, w2 = score(a, z, d, prior["coef_" + name], gram)
        rows.append(row)
        extra["first_" + name] = w
        extra["both_" + name] = w2
    return {
        "run": 6497,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6481, 6482, 6483, 6494, 6495, 6496)],
        "gates": GATES,
        "layout": "By model, method and 96 shuffled ticket requests then 24 general. Review mask from development first-pass absolute OOF 25th percentile. Counts charge every application separately even on identical instructions. Off sign answers the full request.",
    }, {**{k: np.stack([x[k] for x in rows]) for k in rows[0]}, **extra}


if __name__ == "__main__":
    io.save(DEST, *report())
