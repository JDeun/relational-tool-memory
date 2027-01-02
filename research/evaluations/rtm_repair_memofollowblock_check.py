"""R8187. Recount exact follow-up actions and check the three separate gates."""

import numpy as np
from rtm_repair_memofollow_check import _validate


def _gaps(counts):
    alternatives = counts[..., [8, 9, 1, 3, 2]]
    direct = counts[..., 11:].max(axis=-1, keepdims=True)
    return (counts[..., :1] - np.concatenate((alternatives, direct), axis=-1)) / 64


def _interval(wins, group, single):
    # Draw the same families for each method, including the four eligible
    # single-service sentences of each family. Choose the direct winner last.
    draw = np.random.default_rng(818204).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    results = []
    for model in wins:
        families = np.stack(
            [model[single & (group == i)].sum(axis=0) for i in range(16)]
        )
        sample = families[draw].sum(axis=(1, 2))
        results.append(np.percentile(_gaps(sample), [2.5, 97.5], axis=0).T)
    return np.stack(results)


def check(actions, target, group, kind, restored, general, z):
    """Use only the raw actions and labels to derive the expected archive."""
    _validate(actions, target, group, kind, restored, general)
    if actions.shape[-1] != 23:
        raise ValueError("Expected 23 decision methods")
    errors = np.count_nonzero(actions != target[None, ..., None], axis=2)
    wins = errors == 0
    counts = wins.sum(axis=1, dtype=np.int64)
    by_kind = np.stack([wins[:, kind == i].sum(axis=1) for i in range(8)], axis=1)
    language = np.stack(
        [wins[:, group // 8 == i].sum(axis=1) for i in range(2)], axis=1
    )
    focus = (kind >= 2) & (kind <= 5)
    single = by_kind[:, 2:6].sum(axis=1)
    # The main record also affects both cross-service conditions. The
    # partner-only conditions belong to the primary score but must not flip.
    changed = actions[..., 0] != actions[..., 6]
    reactive = (kind // 2) % 2 == 1
    rates = np.column_stack(
        (
            changed[:, reactive].mean(axis=(1, 2)),
            (~changed[:, ~reactive]).mean(axis=(1, 2)),
        )
    )

    interval = _interval(wins, group, focus)
    slot = single[:, 0]
    improved = (
        (slot >= 32)
        & (slot - single[:, 8] >= 8)
        & (interval[:, 0, 0] > 0)
        & (counts[:, 0] >= counts[:, 8])
        & restored
        & general
    )
    # Refit is standalone, not a requirement for the internal advantage.
    refit = (slot - single[:, 9] >= 4) & (interval[:, 1, 0] > 0)
    internal = (
        improved
        & (slot >= single[:, 1:4].max(axis=1) + 2)
        & (slot >= single[:, 11:].max(axis=1) + 2)
        & (interval[:, 2:, 0] > 0).all(axis=1)
        & (slot > single[:, 4:6].max(axis=1))
    )
    result = {
        "counts": counts,
        "single": single,
        "interval": interval,
        "improved": improved,
        "refit": refit,
        "internal": internal,
    }
    expected = {
        **result,
        "wins": wins,
        "accuracy": 1 - errors.sum(axis=1) / 1024,
        "byKind": by_kind,
        "language": language,
        "gateRates": rates,
        "delta": _gaps(single),
    }
    for name, ref in expected.items():
        if ref.dtype.kind == "f":
            np.testing.assert_allclose(
                z[name], ref, atol=1e-12, rtol=0, strict=True, err_msg=name
            )
        else:
            np.testing.assert_array_equal(z[name], ref, strict=True, err_msg=name)
    return result
