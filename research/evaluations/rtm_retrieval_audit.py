"""Replay stored addresses and all pre-write signals without a model or torch."""

import hashlib
import json

import numpy as np


def manifest(path, digest):
    """Parse only the exact bytes covered by a pinned manifest digest."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("Changed attention manifest")
    return json.loads(content)


def _settings(name, metadata, previous):
    run, block = {"qwen": (5888, 12), "gemma": (5889, 17)}[name]
    for doc, expected in ((metadata, run), (previous, run - 17)):
        if (
            doc["run"] != expected
            or doc["name"] != name
            or doc["blockIndex"] != block
            or doc["depth"] // 2 != block
            or doc["ordinary"] != [6, 0]
            or doc["restored"] != 0
            or doc["scale"] != 0.05
        ):
            raise ValueError("Unregistered frozen model settings")
    for field in ("labels", "revision", "depth", "keyBytes"):
        if metadata[field] != previous[field]:
            raise ValueError("Changed setting: " + field)


def _indices(x, shape, limit):
    if x.shape != shape or x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= limit:
        raise ValueError("Invalid retrieval indices")
    return x


def _addresses(text, rows):
    records = text["records"]
    ids = _indices(text["ids"], (112, 3), 168)
    prompts, displays = text["prompts"], text["direct"]
    if (
        records.shape != (168,)
        or prompts.shape != (112,)
        or displays.shape != (224,)
        or len(set(records)) != 168
        or len(set(prompts)) != 112
        or len(set(displays)) != 224
    ):
        raise ValueError("Incomplete display catalog")
    contents = []
    for raw in records:
        if not raw.startswith("Text: ") or not raw.endswith("\nMeaning:"):
            raise ValueError("Invalid isolated record")
        contents.append(raw.removeprefix("Text: ").removesuffix("\nMeaning:"))

    # Verify the exact labels in each displayed choice, including multiline errors.
    # No assumptions about permutation or whether either choice is correct.
    record_ids = _indices(rows["recordIds"], (56,), 168)
    links = _indices(rows["links"], (224, 2), 56)
    if not np.array_equal(record_ids, np.unique(ids[:, 1:])):
        raise ValueError("Incorrect episode store")
    allowed = {}
    for prompt, (note, u, v) in zip(prompts, ids, strict=True):
        question = f"Problem: {contents[note]}\n"
        if prompt != question + "Which error code, A or B?\nAnswer:" or u == v:
            raise ValueError("Inconsistent query record")
        allowed[question] = {u, v}
    for display, (a, b) in zip(displays, record_ids[links], strict=True):
        suffix = (
            f"Which error message fits?\nA. {contents[a]}\nB. {contents[b]}\nAnswer:"
        )
        if not display.endswith(suffix) or allowed.get(
            display.removesuffix(suffix)
        ) != {a, b}:
            raise ValueError("Incorrect key assignment for display")


def _signals(name, text, rows):
    header = text[name + "Header"]
    coeff = text[name + "Theta"]
    lengths, counts = rows["lengths"], rows["counts"]
    ids, margins = rows["tokens"], rows["margins"]
    saved = rows["signal"]
    if (
        header.ndim != 1
        or not 1 <= header.size <= 4
        or coeff.shape != (224, 3)
        or not np.isfinite(coeff).all()
        or lengths.shape != (224,)
        or counts.shape != (224, 2)
        or lengths.dtype.kind not in "iu"
        or counts.dtype.kind not in "iu"
        or (counts[:, 0] <= header.size).any()
        or (counts[:, 0] >= lengths).any()
        or ids.shape != (lengths.sum(),)
        or margins.shape != ids.shape
        or not np.isfinite(margins).all()
        or (np.abs(margins) > 1).any()
        or saved.shape != (224,)
        or not np.isfinite(saved).all()
    ):
        raise ValueError("Invalid retrieval signal inputs")
    expected = np.empty(224)
    start = 0
    for i, (length, active) in enumerate(zip(lengths, counts[:, 0], strict=True)):
        end = start + int(length)
        stop = start + int(active)
        body = start + header.size
        if not np.array_equal(ids[start:body], header) or margins[stop:end].any():
            raise ValueError("Bad heading or noncausal margin")
        # Recover the transformed weight difference before pairing displays.
        x = margins[start:stop].astype(np.float64).clip(-0.999999, 0.999999)
        gap = (np.log1p(x) - np.log1p(-x)) * 0.5
        features = (gap[header.size :].mean(), gap[: header.size].mean(), gap[-1])
        expected[i] = np.dot(features, coeff[i])
        start = end
    if not np.allclose(expected, saved, atol=1e-10, rtol=0):
        raise ValueError("Incorrect unpaired retrieval signal")
    return float(np.max(np.abs(expected - saved)))


def verify(name, text, rows, metadata, previous):
    """Check every display, including errors that would cancel in the paired score."""
    _settings(name, metadata, previous)
    _addresses(text, rows)
    return _signals(name, text, rows)
