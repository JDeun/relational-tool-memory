"""Independent NumPy replay of the development-only directions for R5904/5905."""

import numpy as np

_SHARED = (
    "keys",
    "signal",
    "counts",
    "tokens",
    "lengths",
    "margins",
    "recordTokens",
    "recordLengths",
    "recordIds",
    "links",
)


def _unchanged(name, current, original):
    if (
        current.shape != original.shape
        or current.dtype != original.dtype
        or not np.isfinite(current).all()
        or not np.array_equal(current, original)
    ):
        raise ValueError(f"Changed reference array: {name}")


def _split(train_pairs, fold):
    pairs, assignment = np.asarray(train_pairs), np.asarray(fold)
    if (
        pairs.shape != (64, 2)
        or pairs.dtype.kind not in "iu"
        or pairs.min() < 0
        or pairs.max() >= 224
        or np.unique(pairs).size != 128
        or assignment.shape != (224,)
        or assignment.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid development pairs or display assignment")
    indices = pairs.ravel()
    expected = np.full(224, 16)
    expected[indices] = np.repeat(np.arange(16), 8)
    if not np.array_equal(assignment, expected):
        raise ValueError("Display assignment leaks a tool or mislabels a fold")
    return indices


def _unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or (length <= 0).any():
        raise ValueError("Undefined contrast or hidden direction")
    return x / length


def _replay(dev):
    # Pair rows already put the A-correct display first, including operations
    # for which the historically strict diagnostic appears in the B position.
    contrast = _unit(dev[::2] - dev[1::2])
    # One equal vote per pair. Zero the corresponding four votes in each fold.
    weights = np.ones((17, 64))
    weights[np.arange(64) // 4, np.arange(64)] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    return _unit(weights @ contrast).astype(np.float32)


def verify(v, old, train_pairs, fold):
    """Check immutable baselines, cross-batch state consistency and all 17 fits."""
    indices = _split(train_pairs, fold)
    for key in _SHARED:
        _unchanged(key, v[key], old[key])
    _unchanged("headReference", v["headReference"], old["value"])
    new_logits, old_logits = v["logits"], old["logits"]
    if (
        new_logits.shape != (3, 224, 2)
        or old_logits.shape != new_logits.shape
        or not np.isfinite(new_logits).all()
    ):
        raise ValueError("Invalid model logits")
    _unchanged("off logits", new_logits[1], old_logits[1])
    dev, last, saved = v["devH"], v["lastH"], v["directions"]
    width = old["value"].size
    if (
        not width
        or old["value"].shape != (width,)
        or v["keys"].shape != (56, width)
        or v["signal"].shape != (224,)
        or dev.shape != (128, width)
        or dev.dtype != np.float32
        or last.shape != (224, width)
        or last.dtype.kind != "f"
        or saved.shape != (17, width)
        or saved.dtype != np.float32
        or not all(np.isfinite(x).all() for x in (dev, last, saved))
    ):
        raise ValueError("Invalid direction or hidden array")
    dev = dev.astype(np.float64)
    reference = last[indices].astype(np.float64)
    similarity = (_unit(dev) * _unit(reference)).sum(axis=1).clip(-1, 1)
    relative = np.linalg.norm(dev - reference, axis=1) / np.linalg.norm(
        reference, axis=1
    )
    if not np.isfinite(relative).all() or relative.max() > 0.01:
        raise ValueError("Cross-batch hidden discrepancy exceeds one percent")
    expected = _replay(dev)
    error = np.abs(expected.astype(np.float64) - saved)
    if error.max() > 1e-8:
        raise ValueError("Incorrect fitted direction")
    return {
        "offLogitMax": float(np.abs(new_logits[1] - old_logits[1]).max()),
        "devRelativeMax": float(relative.max()),
        "devCosineMin": float(similarity.min()),
        "directionMax": float(error.max()),
        "directionNormError": float(
            np.abs(np.linalg.norm(saved.astype(float), axis=1) - 1).max()
        ),
    }
