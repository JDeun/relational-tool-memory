"""Independent R6254 controls using only notices, historical receipts and embeddings."""

import math
import re

import numpy as np


def _words(prompt):
    lines = [s.partition("\n")[0] for s in prompt]
    _, marker, note = lines[0].partition(" update. ")
    if not marker or lines[0] != lines[1]:
        raise ValueError("expected the same notice in both display orders")
    return set(re.findall("[a-z]+", note.lower()))


def _cosine(a, b):
    return len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0.0


def _directions(history):
    # Compare outputs only. Trial zero is a single episode; the remaining
    # eight trials contribute one count per changed operation.
    changed = history[..., 1] != history[..., 2]
    episode = changed[..., 0, :].astype(np.int64)
    aggregate = changed[..., 1:, :].sum(axis=-2)
    counts = np.stack((episode, aggregate), axis=-2)
    direction = np.sign(counts[..., 0] - counts[..., 1])
    if np.any(direction == 0) or not np.array_equal(
        direction[:, :, 0], -direction[:, :, 1]
    ):
        raise ValueError("expected opposite, untied historical topic directions")
    return direction[:, :, 0]


def features(a, x):
    """Return channel projections, observed linkage signs and binary word cosines."""
    family, current, past, history, cases = (
        np.asarray(a[key]) for key in ("family", "current", "past", "history", "cases")
    )
    if (
        family.shape != (48,)
        or family.dtype.kind not in "iu"
        or not np.isin(family, range(6)).all()
    ):
        raise ValueError("invalid family indices")
    if current.shape != (48, 2) or past.shape != (6, 2, 2, 2):
        raise ValueError("invalid prompt shapes")
    if history.shape != (6, 2, 2, 9, 2, 3):
        raise ValueError("invalid historical receipts")
    if (
        cases.shape != (4, 2)
        or cases.dtype.kind not in "iub"
        or not np.isin(cases, (0, 1)).all()
        or len(np.unique(cases, axis=0)) != 4
    ):
        raise ValueError("expected four binary linkage pairs")
    cases = cases.astype(np.int64)
    x = np.asarray(x, dtype=np.float64)
    if (
        x.ndim != 3
        or x.shape[:2] != (72, 2)
        or not x.shape[-1]
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid representation table")

    mean = x.mean(axis=1)
    first, second = mean[48:].reshape(6, 2, 2, -1)[family].transpose(2, 0, 1, 3)
    delta = first - second
    centered = mean[:48, None] - (first + second) / 2
    length = (delta * delta).sum(axis=-1)
    projection = 2 * (centered * delta).sum(axis=-1)
    # Coincident endpoints cannot distinguish the two topics.
    sim = np.tanh(
        np.divide(projection, length, out=np.zeros_like(length), where=length > 0)
    )

    directions = _directions(history)
    sign = directions[family[:, None, None], cases[None], np.arange(2)]
    vocabulary = {idx: _words(past[idx]) for idx in np.ndindex(6, 2, 2)}
    words = np.empty((48, 2), dtype=np.float64)
    for i, f in enumerate(family):
        query = _words(current[i])
        for channel in (0, 1):
            words[i, channel] = _cosine(query, vocabulary[f, channel, 0]) - _cosine(
                query, vocabulary[f, channel, 1]
            )
    return sim, sign, words
