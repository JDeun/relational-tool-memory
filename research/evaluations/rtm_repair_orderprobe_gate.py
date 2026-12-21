"""R6658. Read and calibrate the instruction without another test question."""

import numpy as np
import rtm_repair_orderprobe_data as data
import rtm_repair_span_gate as old
import rtm_repair_span_paired as paired

io = data.io
PINS = data.PINS
DEST = data.file(6658, "gate")
HEADS = ("centered", "raw", "trigrams")


def korean(text):
    return np.asarray([any("가" <= c <= "힣" for c in s) for s in text]).astype(int)


def chars(text):
    def grams(t):
        s = t.casefold()
        return [s[j : j + 3] for j in range(len(s) - 2)]

    vocab = sorted({g for s in text[:12] for g in grams(s)})
    key = {g: k for k, g in enumerate(vocab)}
    x = np.zeros((len(text), len(vocab)))
    for i, s in enumerate(text):
        for g in grams(s):
            if g in key:
                x[i, key[g]] += 1
    x = paired.probe.unit(x - x[:12].mean(0))
    w = paired.probe.fit(x[:12], np.tile([1.0, -1.0], 6))
    return paired.probe.predict(x, w)


def predict(text, logits):
    lang = korean(text)
    if logits.shape != (2, 68, 2, 2) or not np.isfinite(logits).all():
        raise ValueError("Invalid logits")
    np.testing.assert_array_equal(lang[:12], np.repeat([0, 1], 6))
    diff = np.subtract(logits[..., 0], logits[..., 1], dtype=np.float64)
    raw = (diff[..., 0] - diff[..., 1]) / 2
    center = raw[:, :12].reshape(2, 2, 6).mean(-1)
    trigram = np.broadcast_to(chars(text), raw.shape)
    score = np.stack([raw - center[:, lang], raw, trigram], 1)
    return raw, center, score


def report():
    a = io.load(data.DEST, PINS[6655])
    text = data.canonical()
    where = {v: i for i, v in enumerate(a["question"])}
    index = np.array([where[s] for s in text])
    if len(where) != 68:
        raise ValueError("Duplicate prompt")
    rows = [
        io.load(data.file(6656 + j, name), PINS[6656 + j])
        for j, name in enumerate(old.MODELS)
    ]
    logits = np.stack([v["logits"][index] for v in rows])
    raw, center, score = predict(text, logits)
    lexicon = {s: i for i, s in enumerate(text) if 12 <= i < 36}
    prefixes = io.load(data.old.DEST, PINS[6619])["prefix"][120:216]
    pos = np.array([lexicon[s.strip().rsplit("\n", 1)[1]] for s in prefixes])
    np.testing.assert_array_equal(np.bincount(pos - 12), np.full(24, 4))
    task = io.load(paired.DEST, PINS[6633])["raw"][:, 0, 1] > 0
    mask = (score[:, :, pos] > 0) & task[:, None, :96]
    return {
        "run": 6658,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6619, 6633, 6655, 6656, 6657)],
        "methods": HEADS,
        "layout": "Canonical instruction order. Raw margins favor inspection when positive. Center and trigram model use only the first 12 training inputs. Mask combines predicted order and R6633 task eligibility, role by role. Token counts are per distinct instruction with both orders.",
    }, {
        "raw": raw,
        "center": center,
        "score": score,
        "mask": mask,
        "task": task,
        "tokens": np.stack([v["length"][index].sum(-1) for v in rows]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
