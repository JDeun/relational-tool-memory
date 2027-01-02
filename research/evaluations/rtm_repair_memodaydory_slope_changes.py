"""Translation-consistent scenario replacement, deletion and restoration plans."""

import numpy as np

DELETE = 16


def _array(value, shape, dtype, name):
    if type(value) is not np.ndarray or value.shape != shape or value.dtype != dtype:
        raise ValueError(f"Invalid {name}")


def plan(layout, yes):
    """Return original codes, row scenario IDs, row bit IDs and one-edit states.

    Each scenario holds four answer bits in question-major, source-minor
    order. Translation pairs share these bits. States[s, code] replaces
    only scenario s, with 16 reserved for whole-scenario deletion.
    """
    _array(layout, (8, 4), np.int64, "layout")
    _array(yes, (8, 4, 2), np.bool_, "answers")
    if not np.array_equal(np.sort(layout.ravel()), np.arange(32)):
        raise ValueError("Layout must permute the 32 translated pairs")

    ordered = np.empty((32, 2), dtype=np.bool_)
    ordered[layout] = yes
    if not np.array_equal(ordered[::2], ordered[1::2]):
        raise ValueError("Translations disagree")
    original = ordered[::2].reshape(8, 4) @ np.array([1, 2, 4, 8], dtype=np.uint8)

    # Preserve the physical order of the 64 individual endpoints.
    pairs = np.repeat(layout.ravel(), 2)
    scenario = pairs // 4
    bit = 2 * ((pairs // 2) % 2) + np.arange(64, dtype=np.int64) % 2
    states = np.broadcast_to(original, (8, 17, 8)).copy()
    index = np.arange(8)
    states[index, :, index] = np.arange(17, dtype=np.uint8)
    return original, scenario, bit, states


def chain(original):
    """Return eight six-step cumulative edit sequences including final restores."""
    _array(original, (8,), np.uint8, "original codes")
    if (original >= DELETE).any():
        raise ValueError("Expected four-bit original codes")
    snapshots = np.empty((48, 8), dtype=np.uint8)
    for i in range(8):
        k = (i + 1) % 8
        current = original.copy()
        edits = (
            (i, original[i] ^ 15),
            (k, DELETE),
            (i, DELETE),
            (k, original[k] ^ 5),
            (i, original[i]),
            (k, original[k]),
        )
        for step, (index, code) in enumerate(edits):
            current[index] = code
            snapshots[6 * i + step] = current
    return snapshots
