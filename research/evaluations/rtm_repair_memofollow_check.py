"""R8172. Independently recount follow-up actions and paired sentence outcomes."""

import numpy as np


def _validate(actions, target, group, kind, restored, general):
    if actions.ndim != 4 or actions.shape[:3] != (2, 128, 8) or actions.shape[3] < 10:
        raise ValueError("Invalid action grid")
    if target.shape != (128, 8):
        raise ValueError("Invalid target grid")
    for x in (actions, target):
        if x.dtype.kind not in "iu" or (x < 0).any() or (x > 1).any():
            raise ValueError("Expected binary integer outcomes")
    for x, width in ((group, 16), (kind, 8)):
        if (
            x.shape != (128,)
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x >= width).any()
        ):
            raise ValueError("Invalid group or condition index")
    seen = np.zeros((16, 8), np.int64)
    np.add.at(seen, (group, kind), 1)
    if not (seen == 1).all():
        raise ValueError("Expected one sentence per group and condition")
    if any(x.shape != (2,) or x.dtype.kind != "b" for x in (restored, general)):
        raise ValueError("Expected Boolean preservation flags")


def _compare(counts):
    fixed = counts[..., 0, None] - counts[..., [1, 3, 2]]
    direct = counts[..., 0] - np.max(counts[..., 8:], axis=-1)
    return np.concatenate((fixed, direct[..., None]), axis=-1) / 128


def _bounds(wins, group):
    # Sample the 16 groups directly. Each selected group contributes all
    # eight sentences. Compute the strongest direct score within each draw.
    rows = np.random.default_rng(816704).integers(8, size=(4096, 2, 8))
    rows += np.array([0, 8])[None, :, None]
    bounds = []
    for model in wins:
        totals = np.stack([model[group == g].sum(axis=0) for g in range(16)])
        sampled = totals[rows].sum(axis=(1, 2))
        bounds.append(np.percentile(_compare(sampled), [2.5, 97.5], axis=0).T)
    return np.stack(bounds)


def check(actions, target, group, kind, restored, general, z):
    """Verify all archived metrics, without using supplied scores to set gates."""
    _validate(actions, target, group, kind, restored, general)
    failures = np.count_nonzero(actions != target[None, :, :, None], axis=2)
    wins = failures == 0
    counts = wins.sum(axis=1, dtype=np.int64)
    language = np.stack(
        [wins[:, group // 8 == i].sum(axis=1) for i in range(2)], axis=1
    )
    by_kind = np.stack([wins[:, kind == i].sum(axis=1) for i in range(8)], axis=1)
    # Only the main-service and cross-service conditions respond to a change
    # of the main receipt. Compare predictions to their own unedited outputs.
    changes = actions[..., 0] != actions[..., 6]
    sensitive = (kind // 2) % 2 == 1
    rates = (
        np.stack(
            (
                changes[:, sensitive].sum(axis=(1, 2)),
                (~changes[:, ~sensitive]).sum(axis=(1, 2)),
            ),
            axis=1,
        )
        / 512
    )
    delta = _compare(counts)
    interval = _bounds(wins, group)
    slot = counts[:, 0]
    improved = (
        restored
        & general
        & (slot >= 64)
        & (slot >= np.maximum(counts[:, 1], counts[:, 3]) + 8)
        & (interval[:, :2, 0].min(axis=1) > 0)
    )
    internal = (
        improved
        & (slot >= np.maximum(counts[:, 2], counts[:, 8:].max(axis=1)) + 4)
        & (slot > np.maximum(counts[:, 4], counts[:, 5]))
        & (interval[:, 2:, 0].min(axis=1) > 0)
    )
    result = {
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "internal": internal,
    }
    expected = {
        **result,
        "wins": wins,
        "accuracy": 1 - failures.sum(axis=1) / 1024,
        "language": language,
        "byKind": by_kind,
        "gateRates": rates,
    }
    for name, ref in expected.items():
        if ref.dtype.kind == "f":
            np.testing.assert_allclose(
                z[name], ref, atol=1e-12, rtol=0, strict=True, err_msg=name
            )
        else:
            np.testing.assert_array_equal(z[name], ref, strict=True, err_msg=name)
    return result
