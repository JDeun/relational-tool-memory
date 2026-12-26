"""R8196. Audit transfer to the seven situations omitted from the tool check."""

import numpy as np


def _validate(actions, target, keep, group, restored, general):
    for values, shape in ((actions, (2, 128, 8, 34)), (target, (128, 8))):
        if (
            values.shape != shape
            or values.dtype.kind not in "biu"
            or not np.isin(values, (0, 1)).all()
        ):
            raise ValueError("Invalid binary actions or targets")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(-1) == 7).all()
    ):
        raise ValueError("Each model must omit exactly one situation per sentence")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected sixteen families of eight sentences")
    if any(x.shape != (2,) or x.dtype.kind != "b" for x in (restored, general)):
        raise ValueError("Expected two Boolean flags for each preservation check")


def _contrasts(totals):
    gains = totals[..., :1] - totals[..., [6, 7, 33, 1, 2, 8]]
    # Take the smallest advantage against the 24 direct methods after pooling.
    direct = (totals[..., :1] - totals[..., 9:33]).min(axis=-1, keepdims=True)
    return np.concatenate((gains, direct), axis=-1)


def check(actions, target, keep, group, restored, general, score):
    """Reconstruct the registered counts, intervals and decisions independently."""
    _validate(actions, target, keep, group, restored, general)
    draw = np.random.default_rng(819104).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    counts = np.empty((2, 34), np.int64)
    rows = np.empty_like(counts)
    rescued = np.empty(2, np.int64)
    lost = np.empty_like(rescued)
    interval = np.empty((2, 7, 2))
    for model in range(2):
        mask = keep[model]
        # Boolean indexing drops the observed state before any comparison.
        actual = actions[model][mask]
        hits = actual == target[mask, None]
        rows[model] = hits.sum(axis=0)
        perfect = hits.reshape(128, 7, 34).all(axis=1)
        counts[model] = perfect.sum(axis=0)
        rescued[model] = np.count_nonzero(perfect[:, 0] & ~perfect[:, 7])
        lost[model] = np.count_nonzero(~perfect[:, 0] & perfect[:, 7])
        families = np.stack(
            [perfect[group == i].sum(axis=0, dtype=np.int8) for i in range(16)]
        )
        totals = families[draw].sum(axis=(1, 2), dtype=np.int64)
        interval[model] = np.percentile(_contrasts(totals) / 128, [2.5, 97.5], axis=0).T

    advantage = _contrasts(counts)
    passed = (advantage >= [8, 8, 8, 2, 2, 2, 2]) & (interval[..., 0] > 0)
    improved = passed[:, 0] & passed[:, 1]
    repair = passed[:, 2] & restored & general
    internal = (
        improved
        & repair
        & passed[:, 3:].all(axis=1)
        & (counts[:, 0] > counts[:, 3])
        & (counts[:, 0] > counts[:, 4])
    )
    verified = {
        "counts": counts,
        "rows": rows,
        "rescued": rescued,
        "lost": lost,
        "delta": advantage / 128,
        "interval": interval,
        "improved": improved,
        "repair": repair,
        "internal": internal,
    }
    for name, reference in verified.items():
        value = np.asarray(score[name])
        if value.shape != reference.shape or value.dtype.kind != reference.dtype.kind:
            raise AssertionError(f"Unexpected shape or dtype for {name}")
        if reference.dtype.kind == "f":
            np.testing.assert_allclose(
                value, reference, atol=1e-12, rtol=0, err_msg=name
            )
        else:
            np.testing.assert_array_equal(value, reference, err_msg=name)
    return verified
