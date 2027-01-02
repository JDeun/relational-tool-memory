"""R8181. Independent recount of frozen follow-up answers by stream."""

import numpy as np

_N = 8192 * 2 * 2


def _gaps(total):
    # The last two axes remain distribution and reader until after summing
    # a whole sample. All 36 direct combinations compete in every draw.
    joint = total[..., 2, :]
    rivals = np.stack(
        (
            total[..., 0, 0],
            total[..., 1, 0],
            joint[..., 1],
            joint[..., 3],
            joint[..., 2],
            total[..., 8:].max(axis=(-2, -1)),
        ),
        axis=-1,
    )
    return (joint[..., :1] - rivals) / _N


def _interval(primary):
    streams = primary.reshape(2, 32, 256, 2, 2, 3, 20).sum(
        axis=(2, 3, 4), dtype=np.int64
    )
    draw = np.random.default_rng(817902).integers(32, size=(4096, 32))
    multiplicity = np.zeros((4096, 32), np.int64)
    np.add.at(multiplicity, (np.arange(4096)[:, None], draw), 1)
    sampled = (multiplicity @ streams.reshape(2, 32, 60)).reshape(2, 4096, 3, 20)
    return np.percentile(_gaps(sampled), (2.5, 97.5), axis=1).transpose(1, 2, 0)


def check(answers, truth, kind, z):
    """Check both gains separately and return only the validated core scores."""
    if answers.shape != (2, 8192, 2, 2, 6, 3, 20) or answers.dtype.kind != "b":
        raise ValueError("Expected Boolean follow-up answers")
    if truth.shape != (8192, 2, 2) or truth.dtype.kind != "b":
        raise ValueError("Expected Boolean targets")
    if (
        kind.shape != (8192,)
        or kind.dtype.kind not in "iu"
        or (kind < 0).any()
        or (kind > 7).any()
    ):
        raise ValueError("Invalid condition kind")
    correct = answers == truth[None, ..., None, None, None]
    times = correct.sum(axis=(1, 3), dtype=np.int64)
    counts = times.sum(axis=1)
    primary = correct[..., 0, :, :]
    rows = primary[..., 0].sum(axis=(2, 3), dtype=np.int64)
    by_kind = np.stack([rows[:, kind == i].sum(axis=1) for i in range(8)], axis=1)
    delta = _gaps(counts[:, 0])
    interval = _interval(primary)
    lower = interval[..., 0]
    improved = (delta[:, :2] >= 0.002).all(axis=1) & (lower[:, :2] > 0).all(axis=1)
    internal = (delta[:, 2:] >= 0.01).all(axis=1) & (lower[:, 2:] > 0).all(axis=1)
    result = {
        "counts": counts,
        "interval": interval,
        "improved": improved,
        "internal": internal,
    }
    expected = {
        **result,
        "rate": counts / _N,
        "times": times,
        "byKind": by_kind,
        "kindN": np.bincount(kind.astype(np.int64), minlength=8),
        "delta": delta,
    }
    for name, ref in expected.items():
        if ref.dtype.kind == "f":
            np.testing.assert_allclose(
                z[name], ref, atol=1e-12, rtol=0, strict=True, err_msg=name
            )
        else:
            np.testing.assert_array_equal(z[name], ref, strict=True, err_msg=name)
    return result
