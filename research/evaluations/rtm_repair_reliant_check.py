"""R7113. Check early episode writes and the signed late answer intervention."""

import numpy as np
from rtm_repair_tagbank_check import _episodes, _read, _states

_SHAPE = (13, 128, 2, 4)
_LATE = (13, 128, 2, 1)


def _labels(raw, block, order, receipt):
    for key, shape in (("tokens", (128, 2)), ("historyTokens", (64, 3))):
        counts = _read(raw, key, shape, "iu")
        if (counts <= 0).any() or (counts != counts[:, :1]).any():
            raise ValueError(f"Missing or unpaired {key}")
    ids = _read(raw, "tagIds", (3,), "iu")
    if (ids < 0).any() or np.unique(ids).size != 3:
        raise ValueError("Expected distinct tag IDs")

    # Signs describe the source labels, even when only the late write is active.
    clean = receipt[order][:, None, :] * np.array([1, -1])[None, :, None]
    labels = np.broadcast_to(clean, _SHAPE).copy()
    labels[0] = 0
    labels[6] *= -1
    for variant in (0, 1):
        selected = (order[:, None] % 2) == variant
        labels[7 + variant] *= np.where(selected, -1, 1)
        labels[9 + variant] *= ~selected
    labels[11, block // 2 == 2] *= -1
    if not np.array_equal(_read(raw, "labels", _SHAPE, "if"), labels):
        raise ValueError("Incorrect episode labels")
    marker = np.full(_SHAPE, ids[0], dtype=ids.dtype)
    marker[1] = ids[clean]
    if not np.array_equal(_read(raw, "marker", _SHAPE, "iu"), marker):
        raise ValueError("Incorrect visible tag")
    labels[[1, 3]] = 0
    return labels


def _early(raw, order, labels, bank, hidden):
    delta = _read(raw, "delta", _SHAPE, "f")
    dot = _read(raw, "dot", _SHAPE, "f")
    off = labels == 0
    if (delta < 0).any() or delta[off].any() or dot[off].any():
        raise ValueError("Invalid write length or nonzero change to inactive tags")

    # The same neutral states are used on all stages. Rebuild A and B once per
    # position and compare the chosen changes at each stage independently.
    errors = np.zeros(2)
    for start in range(0, 128, 16):
        rows = slice(start, start + 16)
        ids = order[rows]
        before = hidden[rows, :, :4].astype(float)
        power = (before * before).sum(-1)
        contrast = (bank[ids, 1] - bank[ids, 2])[:, None]
        for sign, index in ((1, 1), (-1, 2)):
            offset = (bank[ids, index] - bank[ids, 0])[:, None]
            edited = (before + offset).astype(np.float32)
            if not np.isfinite(edited).all():
                raise ValueError("Nonfinite edited state")
            change = edited.astype(float) - before
            length = np.linalg.norm(change, axis=-1) / np.sqrt(power)
            projection = (change * contrast).sum(-1) / power
            used = labels[:, rows] == sign
            de = np.abs(delta[:, rows] - length)[used].max()
            pe = np.abs(dot[:, rows] - projection)[used].max()
            errors = np.maximum(errors, (de, pe))
    return errors


def _late(raw, width):
    head = _read(raw, "head", (2, width), "f").astype(float)
    gain = _read(raw, "gain", (width,), "f").astype(float)
    axis = _read(raw, "axis", (width,), "f")
    target = (head[0] - head[1]) * gain
    norm = np.linalg.norm(target)
    if (
        axis.dtype != np.float64
        or not np.isfinite(norm)
        or norm <= 0
        or np.max(abs(axis - target / norm)) > 1e-10
    ):
        raise ValueError("Invalid normalized answer direction")

    strength = _read(raw, "strength", (13, 128), "f")
    if strength[:3].any() or (abs(strength) > 1).any():
        raise ValueError("Invalid late strength")
    # Only measured summaries are available at the late site. Compare against
    # the intended unit-axis write, allowing for rounding of the edited state.
    expected = 0.02 * strength.astype(float)[..., None, None] * np.array([[1], [-1]])
    delta = _read(raw, "lateDelta", _LATE, "f")
    dot = _read(raw, "lateDot", _LATE, "f")
    if (
        delta.dtype != np.float64
        or dot.dtype != np.float64
        or (delta < 0).any()
        or delta[expected == 0].any()
        or dot[expected == 0].any()
    ):
        raise ValueError("Invalid late measurements")
    return np.array([np.max(abs(delta - abs(expected))), np.max(abs(dot - expected))])


def physical(data, raw):
    """Maximum errors for early length and projection, then late length and projection."""
    block, order, receipt = _episodes(data)
    labels = _labels(raw, block, order, receipt)
    bank, hidden = _states(raw)
    early = _early(raw, order, labels, bank, hidden)
    late = _late(raw, bank.shape[-1])
    errors = np.concatenate([early, late])
    if not np.isfinite(errors).all() or (errors > 2e-6).any():
        raise ValueError(f"Incorrect early or late update: {errors}")
    return errors
