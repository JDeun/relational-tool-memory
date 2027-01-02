"""R6882. Freeze the two mention reads and their five controls without evaluation keys."""

from collections import Counter

import numpy as np
import rtm_repair_binding_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6882, "policy")


def contrast(x):
    if x.shape[1:3] != (2, 2) or not np.isfinite(x).all():
        raise ValueError("Expected first/last and both display orders")
    a = x.astype(np.float64)
    return ((a[:, 0, 0] - a[:, 0, 1]) - (a[:, 1, 0] - a[:, 1, 1])) / 4


def labels(pairs):
    if (
        pairs.shape != (24, 2)
        or pairs.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
    ):
        raise ValueError("Missing historical training pairs")
    y = np.empty(48)
    y[pairs] = [1, -1]
    return y


def ridge(x, y):
    if x.shape[0] != 96 or x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Need 48 training and 48 test requests")
    x = x - x[:48].mean(0)
    scale = np.linalg.norm(x[:48]) / np.sqrt(48)
    if scale <= 0:
        raise ValueError("Missing training contrast")
    d = x[:48] / scale
    b = d.T @ np.linalg.solve(d @ d.T + np.eye(48), y)
    return x[48:] @ b / scale


def lexical(prompt, y):
    if prompt.shape != (96, 2, 2):
        raise ValueError("Wrong prompts")

    def grams(s):
        t = s.split("\n")[3].casefold()
        return Counter(t[k : k + n] for n in range(2, 5) for k in range(len(t) + 1 - n))

    counts = [grams(s) for s in prompt[:, 0, 0]]
    vocab = sorted(set().union(*(c.keys() for c in counts[:48])))
    x = np.asarray([[c[g] for g in vocab] for c in counts], float)
    x *= 1 + np.log(49 / ((x[:48] > 0).sum(0) + 1))
    x /= np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))
    return ridge(x, y)


def predict(raw, pairs, text_score):
    y = labels(pairs)
    if (
        raw["ordinaryError"].shape != (6,)
        or raw["ordinaryError"].max() > 0.002
        or not np.array_equal(raw["ordinaryFirst"], raw["ordinaryLast"])
    ):
        raise ValueError("Bypass mismatch")
    if (
        raw["base"].shape != (96, 2, 2, 2)
        or raw["signed"].shape != (48, 2, 2, 2, 2, 2)
        or raw["sites"].shape != (96, 2, 2, 4)
        or (np.diff(raw["sites"], axis=-1) <= 0).any()
    ):
        raise ValueError("Bad logits or marker positions")
    g = contrast(raw["gradient"])
    # Rebuild the paired regression using only the training split.
    delta = (g[pairs[:, 0]] - g[pairs[:, 1]]) / 2
    scale = np.linalg.norm(delta) / np.sqrt(24)
    if not scale > 0:
        raise ValueError("No paired variance")
    x = delta / scale
    b = x.T @ np.linalg.solve(x @ x.T + np.eye(24), np.ones(24))
    offset = (g[:48] @ b).mean() / scale
    for name, v in (("scale", scale), ("coef", b), ("offset", offset)):
        np.testing.assert_allclose(v, raw[name], rtol=1e-8, atol=1e-10)
    tangent = g[48:] @ b / scale - offset
    clean = contrast(raw["base"][48:])
    direct = clean[:, 0] - clean[:, 1]

    def read(logits):
        a = contrast(logits)
        margin = a[..., 0] - a[..., 1]
        return (margin[..., 0] - margin[..., 1]) * np.linalg.norm(b) / (
            2 * src.SCALE * scale
        ) - offset

    s = raw["signed"]
    written = read(s)
    reversed_memory = s[:, :, :, 0, ::-1, :]
    wrong = read(reversed_memory)
    restored = read(reversed_memory[..., ::-1, :])
    np.testing.assert_array_equal(restored, written[:, 0])
    score = np.stack(
        [written[:, 0], tangent, ridge(g, y), direct, written[:, 1], text_score]
    )
    if not np.isfinite(score).all():
        raise ValueError("Invalid score")
    return score, wrong, restored


def report():
    a = io.load(src.DEST, PINS[6879])
    pairs = a["trainPairs"]
    text = lexical(a["prompt"], labels(pairs))
    rows = [
        predict(io.load(src.file(n, m), PINS[n]), pairs, text)
        for n, m in enumerate(src.MODELS, 6880)
    ]
    return {
        "run": 6882,
        "registration": REG,
        "sources": [PINS[n] for n in (6879, 6880, 6881)],
        "readers": src.READERS,
        "models": src.MODELS,
        "layout": "Positive score prioritizes the first feature in canonical order. Swap the signed response channels to reverse both memories, then swap back. Fixed offset throughout. No test pair or priority used.",
    }, {
        k: np.stack(v)
        for k, v in zip(
            ("score", "wrongScore", "restoredScore"),
            zip(*rows, strict=True),
            strict=True,
        )
    }


if __name__ == "__main__":
    io.save(DEST, *report())
