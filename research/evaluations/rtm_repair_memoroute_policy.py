"""R7466. Predict the required source before choosing a paired output."""

from collections import Counter

import numpy as np
import rtm_repair_memoroute_data as src
from rtm_repair_apimemo_relation import compare

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7466, "policy")
METHODS = (
    "off",
    "always",
    "hidden",
    "characters",
    "known source",
    "hidden/direct",
    "hidden/direct+copy",
    "known/direct+copy",
)
EPS = 1e-10


def ridge(a, b):
    """Training rows alternate S, F. Test rows need no partner, order or label."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or not len(a)
        or len(a) % 2
    ):
        raise ValueError("Bad feature layout")
    for x in [a, b]:
        if not np.isfinite(x).all() or not np.all(np.linalg.norm(x, axis=1) > 0):
            raise ValueError("Degenerate input")
    x = a / np.linalg.norm(a, axis=1, keepdims=True)
    y = np.tile([-1.0, 1.0], len(a) // 2)
    w = x.T @ np.linalg.solve(x @ x.T + 0.01 * np.eye(len(x)), y)
    return (b / np.linalg.norm(b, axis=1, keepdims=True)) @ w, w


def characters(phrases):
    if phrases.shape != (2, 4, 2, 2):
        raise ValueError("Expected independent instruction splits")

    def grams(t):
        return Counter(t[i : i + n] for n in range(2, 6) for i in range(len(t) - n + 1))

    rows = [grams(t) for t in phrases.flatten()]
    keys = sorted(set().union(*rows))
    mat = np.array([[row[k] for k in keys] for row in rows])
    return ridge(mat[:16], mat[16:])[0].reshape(4, 2, 2)


def direct(calls):
    gap = np.empty((32, 2))
    if calls.shape != (32, 3, 3):
        raise ValueError("Invalid calls")
    for i, ((x, a, b), (y, c, d), q) in enumerate(calls):
        for w in (0, 1):
            gap[i, w] = compare(x, (a, b)[w], y, (c, d)[w], *q)[2]
    return gap


def choose(gap):
    return np.where(np.abs(gap) <= 1e-12, 0, np.sign(gap)).astype(np.int8)


def combine(logits, hidden, char, cosine):
    if (
        logits.shape != (3, 2048, 2)
        or hidden.shape != (32, 4, 2, 2, 2)
        or char.shape != (4, 2, 2)
        or cosine.shape != (32, 2)
    ):
        raise ValueError("Invalid paired decisions")
    x = logits.astype(float).reshape(3, 32, 4, 2, 2, 2, 2, 2)
    diff = x[..., 0] - x[..., 1]
    votes = choose(diff[..., 0] - diff[..., 1])
    always = np.moveaxis(votes[1:], 0, -1)
    off = np.broadcast_to(votes[0, ..., None], always.shape)
    mask = hidden[..., None] > EPS
    lexical = char[None, :, :, None, :, None] > EPS
    oracle = np.array([False, True])[:, None]
    fixed = choose(cosine[:, None, None, None, None, :])
    copy = np.array([1, -1], np.int8)[:, None, None]
    return np.stack(
        [
            off,
            always,
            np.where(mask, always, off),
            np.where(lexical, always, off),
            np.where(oracle, always, off),
            np.where(mask, fixed, off),
            np.where(mask, fixed, copy),
            np.broadcast_to(np.where(oracle, fixed, copy), always.shape),
        ],
        axis=-1,
    )


def policy(d, raw):
    if len(raw) != 2 or not np.array_equal(d["rows"], src.ROWS):
        raise ValueError("Unexpected design")
    char = characters(d["phrases"])
    fixed = direct(d["runs"][1])
    out = {"char": char, "fixed": fixed, "methods": np.asarray(METHODS)}
    scores, choices = [], []
    for name, r in zip(src.MODELS, raw, strict=True):
        if (
            r["h"].shape[:2] != (2, 2048)
            or r["logits"].shape != (2, 3, 2048, 2)
            or r["replayError"].shape != (2, 2048)
            or np.max(r["replayError"]) > 0.003
            or not all(np.isfinite(a).all() for a in r.values())
        ):
            raise ValueError("Unexpected replay")
        x = r["h"].astype(float).reshape(2, 1024, 2, -1).mean(2)
        pred, w = ridge(*x)
        out[name + "Weight"] = w
        scores.append(pred.reshape(32, 4, 2, 2, 2))
        choices.append(combine(r["logits"][1], scores[-1], char, fixed))
    return dict(out, hidden=np.stack(scores), votes=np.stack(choices))


def report():
    d = io.load(src.DEST, PINS[7463])
    raw = [io.load(src.file(i, m), PINS[i]) for i, m in enumerate(src.MODELS, 7464)]
    return {
        "run": 7466,
        "registration": REG,
        "sources": [PINS[i] for i in (7463, 7464, 7465)],
        "layout": "Signed source scores and choices. Axes model, pair, style, language, slip index, source, world, method. Positive vote picks candidate zero. Only training instructions used to fit.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
