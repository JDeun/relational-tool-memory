"""R7789. Freeze semantic choices from one request and its two record orders."""

from collections import Counter

import numpy as np
import rtm_repair_memointent_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7789, "policy")
NAMES = (
    "positive",
    "off",
    "negative",
    "mid",
    "centered mid",
    "final",
    "centered final",
    "character",
    "vote",
    "central difference",
    "neutral",
)


def sign(x):
    return np.where(abs(x) <= 1e-12, 0, np.sign(x)).astype(np.int8)


def cosine(x):
    if x.ndim != 4 or x.shape[2] != 4:
        raise ValueError("Expected two records and two unrelated requests")

    def read(h):
        norm = np.sqrt((h * h).sum(-1, keepdims=True))
        u = h / np.where(norm == 0, 1, norm)
        pair = u[:, :, 2:] @ u[:, :, :2].swapaxes(-1, -2)
        return pair[..., 0] - pair[..., 1]

    h = x.astype(float)
    return [read(h), read(h - (h[:, :, :1] + h[:, :, 1:2]) / 2)]


def grams(text):
    t = " ".join(text.lower().split())
    return Counter(t[i : i + 2] for i in range(len(t) - 1))


def chars(texts):
    # Do not share any term frequencies between independent requests.
    out = np.empty((64, 2, 2))
    for i, l, q in np.ndindex(out.shape):
        a, b, r = (grams(texts[i, l, j]) for j in (0, 1, q + 2))
        keys = sorted(a.keys() | b.keys() | r.keys())
        matrix = np.array([[c[k] for k in keys] for c in (a, b, r, r)], float)
        out[i, l, q] = cosine(matrix[None, None])[0][0, 0, 0]
    return out


def policy(d, raw):
    text = chars(d["texts"])
    results = []
    singles = []
    for r in raw:
        z = r["logits"].astype(float)
        if z.shape != (64, 2, 2, 2, 3, 2) or not all(
            np.isfinite(t).all() for t in r.values()
        ):
            raise ValueError("Invalid traces")
        gap = z[..., 0] - z[..., 1]
        one = gap * np.array([1, -1])[:, None]
        a, b, c = one.mean(-2).transpose(3, 0, 1, 2)
        e, f = cosine(r["mid"])
        g, h = cosine(r["final"])
        votes = sign(np.stack([b, f, h, text])).sum(0)
        results.append(
            np.stack(
                [a, b, c, e, f, g, h, text, votes, (a - c) / 2, np.zeros_like(a)], -1
            )
        )
        singles.append(one)
    if len(results) != 2:
        raise ValueError("Missing second model")
    m = np.stack(results)
    return {"margins": m, "vote": sign(m), "single": np.stack(singles)}


def report():
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7787)]
    return {
        "run": 7789,
        "registration": REG,
        "sources": [PINS[n] for n in (7786, 7787, 7788)],
        "methods": NAMES,
        "layout": "Model, item, language, independent request, reader. Positive points to the first canonical record. Single display gaps are oriented to the same record.",
    }, policy(io.load(src.DEST, PINS[7786]), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
