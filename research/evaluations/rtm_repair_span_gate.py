"""R6622. Predict whether to use experience from a question before its options."""

import numpy as np
import rtm_repair_replica_gate as prior
import rtm_repair_span_data as data

io = data.io
PINS = data.PINS
DEST = data.file(6622, "gate")
MODELS = ("qwen", "gemma")
FIELDS = ("middle_mean", "middle_last", "mlpInput_mean", "middle_diff")
HEADS = (*FIELDS, "trigrams", "lengths", "on", "off")
TRAIN = 120
TEST = 120


def classify(u, text):
    """Reuse R6594 training labels, centered unit vectors and ridge intercept."""
    text = np.asarray(text)
    if (
        text.shape != (TRAIN + TEST,)
        or text.dtype.kind != "U"
        or any(not s or "\nA. " in s or "\nB. " in s for s in text)
    ):
        raise ValueError("Expected pre-option prefixes")
    lengths = np.asarray(u["lengths"], dtype=np.float64)
    if (
        lengths.shape != (len(text), 2)
        or not np.isfinite(lengths).all()
        or (lengths < 1).any()
        or (lengths != np.floor(lengths)).any()
        or (lengths[:, 1] > lengths[:, 0]).any()
    ):
        raise ValueError("Invalid prefix or question token count")
    train = lengths[:TRAIN]
    scaled = (lengths - train.mean(0)) / np.maximum(train.std(0), 1e-12)
    features = [np.asarray(u[k], dtype=np.float64) for k in FIELDS]
    if any(
        x.ndim != 2
        or x.shape[0] != len(text)
        or not x.shape[1]
        or not np.isfinite(x).all()
        for x in features
    ):
        raise ValueError("Invalid state matrix")
    # The trigram vocabulary and every column mean are fitted on training only.
    matrices = [*features, prior.ngrams(text), scaled]
    scores = np.stack(
        [*(prior.fit(x)[0] for x in matrices), np.ones(TEST), -np.ones(TEST)]
    )
    if scores.shape != (len(HEADS), TEST) or not np.isfinite(scores).all():
        raise ValueError("Invalid gate scores")
    return scores


def report():
    if prior.TRAIN != TRAIN or prior.probe.RIDGE != 0.1:
        raise ValueError("Unexpected ridge configuration")
    np.testing.assert_array_equal(prior.Y, np.r_[np.ones(48), -np.ones(72)])
    text = io.load(data.file(6619, "data"), PINS[6619])["prefix"]
    rows = []
    for n, name in enumerate(MODELS, start=6620):
        packet = io.load(data.file(n, name), PINS[n])
        rows.append(classify(packet, text))
    score = np.stack(rows)
    return {
        "run": 6622,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6619, 6620, 6621)],
        "models": MODELS,
        "heads": HEADS,
        "ridge": prior.probe.RIDGE,
        "train": TRAIN,
        "layout": "Held scores and strict positive decisions by model, head and prefix. Only the first 48 of the 120 training prefixes have positive labels.",
    }, {"score": score, "active": score > 0}


if __name__ == "__main__":
    io.save(DEST, *report())
