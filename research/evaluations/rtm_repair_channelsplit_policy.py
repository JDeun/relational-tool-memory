"""R7177. Route close channel votes to a frozen readout and isolate its terms."""

import numpy as np
import rtm_repair_blindpair_policy as third
import rtm_repair_followon_policy as second
import rtm_repair_freshtrust_policy as first
import rtm_repair_querybank_policy as fourth
from rtm_repair_orientfit_fit import orientation, vote

REG, io, PINS = fourth.REG, fourth.io, fourth.PINS
PANELS = ((7132, first), (7141, second), (7153, third), (7168, fourth))
TERMS = ("projection", "sign", "agreement", "margin", "cosine")
METHODS = ("hybrid", "learned", "learnedWhenClose", "learnedWhenStrong")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-channelsplit-{label}.json"


DEST = file(7177, "policy")


def predict(gram, beta, route, text, u, s):
    if (
        route.shape != (128, 2)
        or text.shape != (4, 128)
        or beta.shape != (20,)
        or u.shape != (128,)
        or s.shape != (128,)
        or not all(np.isfinite(v).all() for v in (gram, beta, text, u, s))
    ):
        raise ValueError("Invalid text controls or coefficient set")
    slots = route @ np.array([2, 1])
    if not np.array_equal(np.sort(slots), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced route")
    evidence = orientation(gram)[slots].reshape(128, 3, 4).transpose(1, 2, 0)
    signs = vote(text)
    blocks = np.stack([text, signs, *(text * evidence)])
    parts = (blocks * beta.reshape(5, 4, 1)).sum(1)
    masks = (np.arange(32)[:, None] >> np.arange(5)) & 1
    subset = vote(np.tanh((masks @ parts) / 2)).astype(np.int8)
    learned = subset[-1]
    if not np.array_equal(learned, vote(s)):
        raise ValueError("Incorrect reconstruction of the trained readout")
    old = vote(u)
    close = abs(signs.sum(0)) < 2
    choices = np.stack(
        [old, learned, np.where(close, learned, old), np.where(close, old, learned)]
    )
    return parts, subset, choices.astype(np.int8), close


def report():
    panels = []
    sources = []
    for n, module in PANELS:
        d = io.load(module.src.DEST, PINS[n])
        f = io.load(module.DEST, PINS[n + 3])
        sources.extend([PINS[n], PINS[n + 3]])
        panels.append(
            predict(
                d["gram"],
                d["beta"],
                d["index"][:, :2].copy(),
                f["readers"][0, :4],
                f["readers"][0, -1],
                f["signal"][0],
            )
        )
    return {
        "run": 7177,
        "registration": REG,
        "sources": sources,
        "methods": METHODS,
        "terms": TERMS,
        "panels": [n for n, _ in PANELS],
        "layout": "First three panels are diagnostic, last is prospective. Parts are signed logit contributions before division by two. Subset bit i includes term i. No refitting or use of target labels.",
    }, dict(
        zip(
            ("parts", "subset", "choice", "close"),
            (np.stack(a) for a in zip(*panels, strict=True)),
            strict=True,
        )
    )


if __name__ == "__main__":
    io.save(DEST, *report())
