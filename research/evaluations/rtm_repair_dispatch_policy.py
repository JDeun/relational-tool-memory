"""R6901. Freeze four contingent decisions for each reader before evaluation."""

from collections import Counter

import numpy as np
import rtm_repair_dispatch_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6901, "policy")
SWAP = [0, 2, 1, 3]


def lexical(text):
    def grams(x):
        s = x.casefold()
        return Counter(s[i : i + n] for n in (2, 3, 4) for i in range(len(s) - n + 1))

    def cosine(x, y):
        return sum(x[k] * y[k] for k in x) / np.sqrt(
            sum(v * v for v in x.values()) * sum(v * v for v in y.values())
        )

    result = []
    for prompt in text:
        a, b, q, *_ = prompt.splitlines()
        raw = grams(q.partition(": ")[2])
        result.append(cosine(raw, grams(a[3:])) - cosine(raw, grams(b[3:])))
    return np.asarray(result)


def route(z):
    # Ties give equal weight to the two records.
    w = np.where(abs(z) <= 1e-12, 0.5, z > 0)
    return w[:, None] * src.SIGNS[:, 0] + (1 - w[:, None]) * src.SIGNS[:, 1]


def average(x):
    if x.shape != (48, 2, 4):
        raise ValueError("Need two orders and all four state pairs")
    return (x[:, 0] + x[:, 1][:, SWAP]) / 2


def internal(y):
    x = average(y[..., 0].astype(float) - y[..., 1])
    return (x - x[:, ::-1]) / 2


def tangent(g, unit):
    z = g.astype(float)
    same = (z[:, :, 0] + z[:, :, 1]) @ unit[0].astype(float)
    diff = (z[:, :, 0] - z[:, :, 1]) @ unit[1].astype(float)
    return average(np.stack([-same, -diff, diff, same], -1))


def audit(raw):
    if (
        raw["ordinaryError"].shape != (6,)
        or raw["ordinaryError"].max() > 0.002
        or not np.array_equal(raw["ordinaryFirst"], raw["ordinaryLast"])
    ):
        raise ValueError("Bypass mismatch")
    signs = raw["correctionSigns"]
    logits = raw["correctionLogits"]
    if (
        signs.shape != (3, 4, 2)
        or not np.isin(signs, [-1, 1]).all()
        or not np.array_equal(signs[0], signs[2])
        or (signs[0] != signs[1]).sum() != 2
    ):
        raise ValueError("Correction mismatch")
    np.testing.assert_allclose(logits[0], logits[2], rtol=0, atol=0.002)
    np.testing.assert_array_equal(logits[0].argmax(-1), logits[2].argmax(-1))
    # Check that the actual receipt run equals the corresponding state-table entry.
    idx = (signs[..., 0] > 0).astype(int) * 2 + (signs[..., 1] > 0).astype(int)
    replay = raw["signed"].reshape(96, 4, 2)[int(raw["correctionIndex"])][idx]
    np.testing.assert_allclose(logits, replay, atol=0.002, rtol=0)
    return np.array(
        [
            abs(logits[2] - logits[0]).max(),
            abs(logits - replay).max(),
            raw["ordinaryError"].max(),
        ]
    )


def predict(raw, lex):
    y = internal(raw["signed"])
    direct = tangent(raw["gradient"][48:], raw["unit"])
    z = raw["route"].astype(float)
    pick = ((z[:, 0, 0] - z[:, 0, 1]) - (z[:, 1, 0] - z[:, 1, 1])) / 2
    clean = raw["base"][48:].astype(float).mean(1)
    off = np.broadcast_to((clean[:, 0] - clean[:, 1])[:, None], y.shape)
    null = np.zeros_like(off)
    scores = np.stack(
        [
            y,
            direct,
            route(pick),
            internal(raw["literal"]),
            route(lex),
            off,
            null,
            y[:, SWAP],
            null,
        ]
    )
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite response")
    return scores, pick, audit(raw)


def report():
    data = io.load(src.DEST, PINS[6898])
    lex = lexical(data["route"][48:, 0])
    responses = [
        predict(io.load(src.file(n, name), PINS[n]), lex)
        for n, name in enumerate(src.MODELS, 6899)
    ]
    scores, pick, errors = [np.stack(v) for v in zip(*responses, strict=True)]
    return {
        "run": 6901,
        "registration": REG,
        "sources": [PINS[n] for n in (6898, 6899, 6900)],
        "readers": src.READERS,
        "models": src.MODELS,
        "layout": "By model, reader, ticket and corrected state pair in canonical --,-+,+-,++ order. Zero denotes a tie. Strong side and oracle are set during scoring. Errors cover actual restoration, receipt run vs signed response table, and ordinary bypass.",
    }, {
        "score": scores,
        "choice": (scores > 1e-12).astype(np.int8) - (scores < -1e-12).astype(np.int8),
        "route": pick,
        "lexical": lex,
        "errors": errors,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
