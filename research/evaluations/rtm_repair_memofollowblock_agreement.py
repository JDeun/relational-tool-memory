"""Descriptive R8185 agreement checks. These counts do not alter any gate."""

from itertools import product

import numpy as np

_SLOT, _TRANSFER, _NEAREST = 0, 11, 12


def _binary(x, shape, name):
    if x.shape != shape or x.dtype.kind not in "biu" or not np.isin(x, (0, 1)).all():
        raise ValueError(f"Expected binary {name} of shape {shape}")


def _scopes(actions, kind):
    _binary(actions, (2, 128, 8, 23), "actions")
    if (
        kind.shape != (128,)
        or kind.dtype.kind not in "iu"
        or not np.isin(kind, range(8)).all()
    ):
        raise ValueError("Expected 128 condition kinds in 0..7")
    return np.ones(128, dtype=bool), (kind >= 2) & (kind <= 5)


def _count(mask, scopes):
    return np.stack(
        [mask[:, use].reshape(2, -1).sum(axis=1, dtype=np.int64) for use in scopes],
        axis=1,
    )


def nearest_agreement(actions, kind):
    """Compare transfer and centered nearest actions without reading test labels.

    All arrays use model rows and scope columns (all, single-service).
    A nearest-neighbor tie can make the two methods disagree.
    """
    return _nearest(actions, _scopes(actions, kind))


def _nearest(actions, scopes):
    sentences = _count(np.ones((2, 128), dtype=bool), scopes)
    rows = 8 * sentences
    matches = _count(actions[..., _TRANSFER] == actions[..., _NEAREST], scopes)
    return {
        "sentences": sentences,
        "rows": rows,
        "nearestMatches": matches,
        "nearestIdentical": (rows > 0) & (matches == rows),
    }


def agreement(actions, target, kind):
    """Count changes when replacing direct transfer with the internal writer.

    A rescue turns an incorrect direct decision into a correct internal one.
    A loss does the reverse. A sentence must get all eight rows right.
    Row matches include equal wrong decisions. Axes match nearest_agreement.
    """
    _binary(target, (128, 8), "target")
    scopes = _scopes(actions, kind)
    result = _nearest(actions, scopes)
    internal, direct = actions[..., _SLOT], actions[..., _TRANSFER]
    before, after = direct == target, internal == target
    result["rowMatches"] = _count(internal == direct, scopes)
    result["lostRows"] = _count(before & ~after, scopes)
    result["rescuedRows"] = _count(~before & after, scopes)
    direct_wins, slot_wins = before.all(axis=2), after.all(axis=2)
    result["lostSentences"] = _count(direct_wins & ~slot_wins, scopes)
    result["rescuedSentences"] = _count(~direct_wins & slot_wins, scopes)
    return result


def profile_identity():
    """Verify exact expansion of the eight registered signed truth tables.

    The four basis columns are orthogonal across the full factorial grid.
    Opposite conditions have opposite coefficient rows, in R8167 kind order.
    """
    quantity, main, partner = np.array(list(product((False, True), repeat=3))).T
    tests = np.stack(
        (
            quantity,
            ~quantity,
            main,
            ~main,
            partner,
            ~partner,
            main == partner,
            main != partner,
        )
    )
    profiles = np.where(tests, 1, -1)
    q, a, b = np.where(np.stack((quantity, main, partner)), 1, -1)
    basis = np.column_stack((q, a, b, a * b))
    np.testing.assert_array_equal(basis.T @ basis, 8 * np.eye(4))
    coefficients = profiles @ basis / 8
    np.testing.assert_array_equal(coefficients[::2], np.eye(4))
    np.testing.assert_array_equal(coefficients[1::2], -np.eye(4))
    np.testing.assert_array_equal(coefficients.T @ coefficients, 2 * np.eye(4))
    np.testing.assert_array_equal(coefficients @ basis.T, profiles)
    return coefficients
