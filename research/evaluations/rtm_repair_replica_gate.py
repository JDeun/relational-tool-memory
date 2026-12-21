"""R6594. Fit applicability on old text before displays and predict unlabeled prompts."""

import numpy as np
import rtm_repair_replica_trust as trust

data = trust.data
PINS = data.PINS
io = data.io
probe = trust.prior.probe
DEST = data.file(6594, "gate")
NAMES = ("middle", "mlpInput", "trigram", "length", "on", "off")
TRAIN = 120
Y = np.r_[np.ones(48), -np.ones(72)]


def ngrams(text):
    def grams(s):
        s = s.casefold()
        return [s[i : i + 3] for i in range(len(s) - 2)]

    vocab = {
        g: i for i, g in enumerate(sorted({g for s in text[:TRAIN] for g in grams(s)}))
    }
    matrix = np.zeros((len(text), len(vocab)))
    for i, s in enumerate(text):
        for g in grams(s):
            if g in vocab:
                matrix[i, vocab[g]] += 1
    return matrix


def size(text):
    x = np.array([[len(s), sum("가" <= v <= "힣" for v in s) / len(s)] for s in text])
    return x / np.maximum(x[:TRAIN].std(0), 1e-12)


def fit(x):
    center = x[:TRAIN].mean(0, dtype=np.float64)
    a = probe.unit(x - center)
    w = probe.fit(a[:TRAIN], Y)
    return probe.predict(a[TRAIN:], w), w, center


def classify(u, text):
    if len(text) != 288 or any("\nA. " in s or "\nB. " in s for s in text):
        raise ValueError("Unexpected prompt")
    scores = []
    params = {}
    for key, x in zip(
        NAMES[:4],
        (u["prefix_middle"], u["prefix_mlpInput"], ngrams(text), size(text)),
        strict=True,
    ):
        pred, w, center = fit(x)
        params[key + "_coef"] = w
        params[key + "_mean"] = center
        scores.append(pred)
    scores = np.stack([*scores, np.ones_like(scores[0]), -np.ones_like(scores[0])])
    if scores.shape != (len(NAMES), 168) or not np.isfinite(scores).all():
        raise ValueError("Invalid gate decisions")
    return {"score": scores, "active": scores >= 0, **params}


def report():
    text = io.load(data.DEST, PINS[6587])["prefix"]
    d = {}
    for j, name in enumerate(trust.MODELS):
        u = io.load(data.file(6588 + j, name), PINS[6588 + j])
        d[name] = classify(u, text)
    return {
        "run": 6594,
        "registration": data.REG,
        "sources": [PINS[k] for k in (6587, 6588, 6589)],
        "models": trust.MODELS,
        "rules": NAMES,
        "ridge": probe.RIDGE,
        "layout": "Applicability scores and decisions by model, gate and held prompt. Every representation uses only a pre-option prefix. Fitted means, vocabulary and coefficients use 120 old prefixes. No input group label or target supplied for held inference.",
    }, {
        "active": np.stack([u["active"] for u in d.values()]),
        "score": np.stack([u["score"] for u in d.values()]),
        **{
            name + "_" + k: x
            for name, u in d.items()
            for k, x in u.items()
            if k not in ("active", "score")
        },
    }


if __name__ == "__main__":
    io.save(DEST, *report())
