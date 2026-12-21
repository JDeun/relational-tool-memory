"""R6633. Fit one contrast on paired instructions and one task filter."""

import numpy as np
import rtm_repair_span_gate as old

io = old.io
PINS = old.PINS
data = old.data
REG = "6541948c1c564c83a6ced0328360b1a33e8779d1"
DEST = data.file(6633, "paired")
HEADS = (*old.FIELDS, "trigrams", "questionTrigrams", "singleQuestionTrigrams")
probe = old.prior.probe


def split(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[0] != 240 or not np.isfinite(x).all():
        raise ValueError("Unexpected features")
    a = probe.unit(x - x[:96].mean(0))
    contrasts = a[:48] - a[48:96]
    system = contrasts @ contrasts.T + probe.RIDGE * np.eye(48)
    w = contrasts.T @ np.linalg.solve(system, np.ones(48))
    role = a[120:] @ w
    b = probe.unit(x - x[:120].mean(0))
    task = probe.predict(b[120:], probe.fit(b[:120], np.r_[np.ones(96), -np.ones(24)]))
    return np.stack((role, task))


def features(u, text):
    lines = np.array([s.removesuffix("\n").rsplit("\n", 1)[-1] + "\n" for s in text])
    short = old.prior.ngrams(lines)
    pairs = np.stack(
        [split(x) for x in [*[u[k] for k in old.FIELDS], old.prior.ngrams(text), short]]
    )
    single = old.prior.fit(short)[0]
    score = np.vstack([pairs.min(1), single])
    return pairs, score


def report():
    text = io.load(data.DEST, PINS[6619])["prefix"]
    z = [
        features(io.load(data.file(6620 + j, m), PINS[6620 + j]), text)
        for j, m in enumerate(old.MODELS)
    ]
    raw, score = (np.stack(f) for f in zip(*z, strict=True))
    np.testing.assert_array_equal(score[0, 4:], score[1, 4:])
    if score.shape != (2, 7, 120) or not np.isfinite(score).all():
        raise ValueError("Invalid prediction")
    return {
        "run": 6633,
        "registration": REG,
        "sources": [PINS[n] for n in (6619, 6620, 6621)],
        "heads": HEADS,
        "layout": "Training pairs supply the contrast only. The task classifier distinguishes the two ticket roles together from ordinary prompts. Both scores must be positive. Last method is an unpaired ridge on question-only trigrams.",
    }, {"raw": raw, "score": score, "active": score > 0}


if __name__ == "__main__":
    io.save(DEST, *report())
