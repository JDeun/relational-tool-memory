"""R7791. Independent two-display semantic intent votes and grouped scores."""

from collections import Counter
from itertools import pairwise
from math import sqrt

import numpy as np
from rtm_repair_apimemo_verify import _check


def _sign(a):
    return np.where(abs(a) <= 1e-12, 0, np.sign(a)).astype(np.int8)


def _numeric(a, shape):
    x = np.asarray(a)
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Malformed intent capture")
    return x.astype(np.float64, copy=False)


def _display(logits):
    x = _numeric(logits, (64, 2, 2, 2, 3, 2))
    contrast = x[..., 0] - x[..., 1]
    return (contrast[..., 0, :] - contrast[..., 1, :]) / 2


def _semantic(raw):
    x = np.asarray(raw)
    if x.ndim != 4 or x.shape[-1] < 1:
        raise ValueError("Missing sentence vectors")
    x = _numeric(x, (64, 2, 4, x.shape[-1]))

    def compare(v):
        length = np.linalg.norm(v, axis=-1, keepdims=True)
        unit = np.divide(v, length, out=np.zeros_like(v), where=length > 0)
        contrast = unit[:, :, 0] - unit[:, :, 1]
        return np.einsum("ilqd,ild->ilq", unit[:, :, 2:], contrast)

    center = x[:, :, :2].mean(2, keepdims=True)
    return compare(x), compare(x - center)


def _grams(s):
    return Counter(pairwise(" ".join(s.lower().split())))


def _similarity(a, b):
    denom = sum(x * x for x in a.values()) * sum(x * x for x in b.values())
    return sum(n * b[g] for g, n in a.items()) / sqrt(denom) if denom else 0.0


def _lexical(texts):
    texts = np.asarray(texts)
    if texts.shape != (64, 2, 4) or texts.dtype.kind != "U":
        raise ValueError("Expected bilingual records and requests")
    delta = np.empty((64, 2, 2))
    for i, l in np.ndindex(64, 2):
        left, right = map(_grams, texts[i, l, :2])
        for q in range(2):
            request = _grams(texts[i, l, q + 2])
            delta[i, l, q] = _similarity(request, left) - _similarity(request, right)
    return delta


def decisions(d, raw):
    if len(raw) != 2:
        raise ValueError("Two backbones required")
    out = np.zeros((2, 64, 2, 2, 11), np.int8)
    chars = _lexical(d["texts"])
    for m, r in enumerate(raw):
        vote = out[m]
        margin = _display(r["logits"])
        vote[..., :3] = _sign(margin)
        for first, name in ((3, "mid"), (5, "final")):
            plain, centered = _semantic(r[name])
            vote[..., first] = _sign(plain)
            vote[..., first + 1] = _sign(centered)
        vote[..., 7] = _sign(chars)
        vote[..., 8] = np.sign(vote[..., [1, 4, 6, 7]].sum(-1))
        # The difference operates on the original continuous contrasts.
        vote[..., 9] = _sign((margin[..., 0] - margin[..., 2]) / 2)
    return out


def recount(vote):
    # Two points per correct answer, one per tie. Every task contributes
    # the same number of independent request evaluations in both languages.
    points = 1 + vote * np.array([1, -1])[:, None]
    return {
        "groups": points.reshape(2, 16, 4, 2, 2, 11).sum((2, 3, 4)) / 32,
        "overall": points.sum((1, 2, 3)) / 512,
        "language": points.sum((1, 3)) / 256,
        "domain": points.reshape(2, 2, 32, 2, 2, 11).sum((2, 3, 4)) / 256,
    }


def verify(d, raw, z, y):
    vote = decisions(d, raw)
    _check({"vote": z["vote"]}, {"vote": vote})
    metrics = recount(vote)
    _check({k: y[k] for k in metrics}, metrics)
    return {"vote": vote, **metrics}


def report(*, save=False):
    import rtm_repair_memointent_data as src

    sources = tuple(range(7786, 7791))
    labels = ("data", "qwen", "gemma", "policy", "score")
    d, q, g, z, y = (
        src.io.load(src.file(n, label), src.PINS[n])
        for n, label in zip(sources, labels, strict=True)
    )
    result = verify(d, [q, g], z, y)
    metadata = {
        "run": 7791,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Reconstruct display contrasts, raw and record-centered vector similarities and counted Unicode bigrams. Recount all eleven votes by family, language and domain.",
    }
    if save:
        src.io.save(src.file(7791, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
