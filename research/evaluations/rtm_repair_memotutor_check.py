"""R8226. Independent check of full-profile success under three reply conditions."""

import numpy as np


def _gaps(totals):
    # The first seven columns are the candidate, three alternative arms, two
    # reply controls and the slot reader. Re-select among the 24 other readers.
    direct = totals[..., 7:].max(axis=-1, keepdims=True)
    references = np.concatenate((totals[..., 1:7], direct), axis=-1)
    return (totals[..., :1] - references) / (128 * 5)


def _interval(per_word, group):
    families = np.stack(
        [per_word[:, group == g].sum(axis=1) for g in range(16)], axis=1
    )
    draws = np.random.default_rng(822404).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    freq = (draws.reshape(4096, 16, 1) == np.arange(16)).sum(axis=1)
    gaps = _gaps(freq @ families)
    return np.quantile(gaps, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def check(logits, reply, target, keep, group, comparators, score):
    """Compare the frozen scores against a paired reconstruction from logits."""
    if (
        logits.shape != (2, 5, 4, 128, 3, 8)
        or logits.dtype != np.float64
        or not np.isfinite(logits).all()
    ):
        raise ValueError(
            "Expected finite float64 logits on five seeds and three branches"
        )
    for x, dim in ((reply, (2, 128)), (target, (128, 8))):
        if x.shape != dim or x.dtype.kind not in "iu" or not np.isin(x, (0, 1)).all():
            raise ValueError("Expected binary replies and targets")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(axis=2) == 7).all()
    ):
        raise ValueError("Keep seven states per wording and model")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected 16 families of eight wordings")
    if comparators.shape != (2, 128, 8, 25) or comparators.dtype.kind != "b":
        raise ValueError("Expected a slot reader and 24 direct readers")

    # Grade each seed before averaging. A single missed retained decision
    # invalidates that seed's entire wording, regardless of the other seeds.
    correct = (logits > 0) == target[None, None, None, :, None, :]
    complete = (correct | ~keep[:, None, None, :, None, :]).all(axis=-1)
    wins = complete.sum(axis=1, dtype=np.int64)
    branch = reply.astype(np.int64)
    order = np.stack((1 + branch, np.zeros_like(branch), 2 - branch), axis=-1)
    ordered = np.take_along_axis(wins, order[:, None], axis=3)
    rate = ordered.sum(axis=2) / (128 * 5)

    matched = (comparators == target[None, :, :, None]) | ~keep[..., None]
    controls = 5 * matched.all(axis=2)
    per_word = np.concatenate(
        (
            ordered[:, 3, :, :1],
            ordered[:, :3, :, 0].transpose(0, 2, 1),
            ordered[:, 3, :, 1:],
            controls,
        ),
        axis=-1,
    )
    delta = _gaps(per_word.sum(axis=1))
    interval = _interval(per_word, group)
    passed = (delta >= (0.02, 0.02, 0.02, 0.05, 0.05, 0.02, 0.02)) & (
        interval[..., 0] > 0
    )
    result = {
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :3].all(axis=1),
        "usesReply": passed[:, 3:5].all(axis=1),
        "ahead": passed[:, 5:].all(axis=1),
    }
    for name, value in result.items():
        saved = np.asarray(score[name])
        if saved.shape != value.shape or saved.dtype != value.dtype:
            raise AssertionError(f"Invalid shape or dtype for {name}")
        np.testing.assert_allclose(saved, value, atol=1e-12, rtol=0, err_msg=name)
    return result
