"""Replay nested replica errors and three thresholds on the same observations."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodaycausewrite_replay import infer
from rtm_repair_memodaycopyplan_replay import _replay
from rtm_repair_memodaytwincache_data import generate

eq = np.testing.assert_array_equal


def replay(bank, plan):
    """Return bank and source codes for half, three-quarter and historical trust."""
    sample = generate(history.read(9329)["route"], 973201)
    draw = np.random.default_rng(973202).integers(4, size=(512, 32))
    mask = draw[:, None, :] < np.arange(1, 4)[None, :, None]
    eq(bank["mask"], mask, strict=True)
    # Select entire site pairs from the shared and independent worlds. The
    # first replica is identical, so only the second response can change.
    original = sample["cache"]
    sample["cache"] = np.where(
        mask[:, :, None, None, :], original[:, None, 1], original[:, None, 0]
    )
    for key, value in sample.items():
        eq(bank[key], value, strict=True)
    matches = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(matches.sum((1, 3)) >= 32, 1, -1))

    groups = _replay(bank, plan, 973203)[..., 0, :]
    split = (groups == 4).any(axis=-1, keepdims=True)
    cause = np.where(split, infer(groups), 2)
    old = bank["old"][:, None, None, None, :]
    prob = bank["prob"][..., 0, :]
    # On an exact tie retain the historical direction, including at 0.75.
    # The third arm never flips but still uses the same inferred bank.
    directions = np.stack([np.where(prob > p, -old, old) for p in (0.5, 0.75, 1.0)])
    indices = (3 * cause + 1 + directions).astype(np.uint8)
    eq(indices[..., :2, :], indices[..., 2:, :])
    return indices
