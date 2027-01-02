"""R8320. Compare actions on paired permissions with crossed wording uncertainty."""

import numpy as np


def _delta(counts):
    # Select the strongest direct rule separately for each resampled panel.
    direct = counts[..., 4:15].max(axis=-1, keepdims=True)
    rivals = np.concatenate((counts[..., 1:4], direct, counts[..., 15:]), axis=-1)
    return (counts[..., :1] - rivals) / 256.0


def metrics(allow, action, target, noun, verb):
    """Require correct revocation, permission and permitted action for each order."""
    allow, action, target, noun, verb = map(
        np.asarray, (allow, action, target, noun, verb)
    )
    if allow.shape != (128, 2, 2) or allow.dtype.kind != "b":
        raise ValueError("Expected two Boolean permission decisions in each order")
    if action.shape != (128, 2, 16) or action.dtype.kind != "b":
        raise ValueError("Expected sixteen Boolean actions in each order")
    for x, n in ((target, 2), (noun, 8), (verb, 8)):
        if x.shape != (128,) or x.dtype.kind not in "iu" or ((x < 0) | (x >= n)).any():
            raise ValueError("Invalid target or wording index")
    cell = 8 * noun.astype(np.int64) + verb.astype(np.int64)
    if not np.all(np.bincount(cell, minlength=64) == 2):
        raise ValueError("Each noun and verb combination needs two requests")

    paired = ~allow[..., 0] & allow[..., 1]
    hits = paired[..., None] & (action == target[:, None, None])
    cells = np.zeros((64, 16), dtype=np.int64)
    np.add.at(cells, cell, hits.sum(axis=1))
    joint = cells.sum(axis=0)
    delta = _delta(joint)

    # Each cell retains both languages and both orders in every draw.
    draws = np.random.default_rng(832004).integers(8, size=(4096, 2, 8))
    freq = np.eye(8, dtype=np.int64)[draws].sum(axis=2)
    weights = freq[:, 0, :, None] * freq[:, 1, None, :]
    samples = _delta(weights.reshape(4096, 64) @ cells)
    interval = np.percentile(samples, [2.5, 97.5], axis=0).T
    passes = (delta >= 0.02) & (interval[:, 0] > 0)
    return {
        "joint": joint,
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(passes[:2].all()),
        "internal": np.asarray(passes.all()),
    }
