"""Verify frozen R8077 actions using only public observations and R8065 choices."""

import numpy as np


def _codes(bits):
    # All 48 supported inputs have at least one successful current observation.
    if not np.isin(bits, (0, 1)).all() or not bits[..., 4:].any(-1).all():
        raise ValueError("Unknown public observation")
    return bits.astype(np.int64) @ np.array([32, 16, 8, 4, 2, 1])


def _lookup(d, y):
    south = d["site"] == "south"
    transport = d["transport"][south]
    preferred = d["preferred"][south]
    if (
        south.sum() != 64
        or not np.isin(transport, ("openapi", "mcp")).all()
        or not np.isin(preferred, ("amber", "slate")).all()
    ):
        raise ValueError("Expected the southern R8062 public grid")
    bits = np.column_stack(
        (
            transport == "mcp",
            preferred == "slate",
            d["reliability"][south],
            d["past"][south],
            d["current"][south],
            d["probe"][south],
        )
    )
    key = _codes(bits)
    if np.unique(key).size != 48:
        raise ValueError("Incomplete public grid")
    pred, direct = y["pred"], y["direct"]
    for data, shape in ((pred, (2, 64, 10, 2)), (direct, (64, 5, 2))):
        if data.shape != shape or data.dtype.kind not in "iu":
            raise ValueError("Invalid frozen action array")

    # With both checks successful, the north table favors 6 or 7 by
    # past XOR flag. Ignoring past gives a tie, resolved to the lower amount.
    _, lane, flag, past, current, probe = bits.astype(int).T
    ambiguous = current & probe
    route = lane ^ (1 - probe)
    full = np.stack((route, np.where(ambiguous, 6 + (past ^ flag), 8)), axis=-1)
    reduced = np.stack((route, np.where(ambiguous, 6, 8)), axis=-1)
    np.testing.assert_array_equal(direct[:, 0], full)
    np.testing.assert_array_equal(direct[:, 2], reduced)

    # Check every row after indexing, including duplicates. A missing or
    # flipped history must agree with its counterpart on the opposite row.
    lookup = np.zeros((64, 3, 3, 2), dtype=np.int64)
    for direction, arm, table in ((1, 0, full), (0, 5, reduced)):
        rows = np.concatenate(
            (pred[:, :, arm].transpose(1, 0, 2), table[:, None]), axis=1
        )
        lookup[key, direction + 1] = rows
        np.testing.assert_array_equal(lookup[key, direction + 1], rows)
    np.testing.assert_array_equal(lookup[key, 1], lookup[key ^ 4, 1])
    lookup[:, 0] = lookup[np.arange(64) ^ 4, 2]
    np.testing.assert_array_equal(lookup[key, 0, :2], pred[:, :, 7].transpose(1, 0, 2))
    return lookup


def verify_actions(d, y, public, choices, actions):
    """Check every strategy against the frozen arm for its own transport."""
    if (
        public.ndim != 4
        or not public.size
        or public.shape[2:] != (8, 6)
        or public.dtype.kind not in "iu"
    ):
        raise ValueError("Expected eight public requests with six binary columns")
    grid = public.shape[:2]
    if (
        choices.shape != (*grid, 2, 6)
        or choices.dtype.kind != "i"
        or not np.isin(choices, (-1, 0, 1)).all()
        or actions.shape != (*grid, 8, 6, 3, 2)
        or actions.dtype.kind not in "iu"
        or not np.isin(actions[..., 0], (0, 1)).all()
        or not np.isin(actions[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Invalid strategy choices or lane and amount actions")
    key = _codes(public)
    direction = np.take_along_axis(choices, public[..., :1], axis=2)
    expected = _lookup(d, y)[key[..., None], direction + 1]
    np.testing.assert_array_equal(actions, expected)
    return True
