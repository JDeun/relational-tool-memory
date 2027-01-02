"""R8258, R8261. Paired changes in seven-state decisions on the two histories."""

import numpy as np


def paired(actions, target, keep, group, fixed, start, stop, tail, seed):
    if (
        actions.shape != (2, 128, 8, (35 if start == 9 else 30))
        or actions.dtype.kind != "b"
    ):
        raise ValueError("Incorrect reader layout")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(2) == 7).all()
        or target.shape != (128, 8)
        or not np.isin(target, (0, 1)).all()
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Incorrect seven-row panel or families")
    hits = (actions == target[None, :, :, None]) & keep[..., None]
    wins = hits.sum(2) == 7
    counts = wins.sum(1)

    def diff(n):
        best = n[..., start:stop].max(axis=-1, keepdims=True)
        return (
            n[..., :1] - np.concatenate([n[..., fixed], best, n[..., tail]], axis=-1)
        ) / 128

    samples = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    samples[:, 1] += 8
    freq = np.zeros((4096, 16), np.int64)
    np.add.at(freq, (np.arange(4096)[:, None], samples.reshape(4096, 16)), 1)
    grouped = wins[:, group.argsort()].reshape(2, 16, 8, -1).sum(2)
    interval = np.quantile(diff(freq @ grouped), (0.025, 0.975), axis=1).transpose(
        1, 2, 0
    )
    return wins, {
        "rows": hits.sum((1, 2)),
        "counts": counts,
        "delta": diff(counts),
        "interval": interval,
    }


def metrics(actions, target, keep, group, restored, general):
    # Slot minus prior, noQuery, noHistory, noCheck, opposite, external,
    # off, best direct and direct application of the same winning rule.
    w, z = paired(
        actions, target, keep, group, [1, 4, 6, 7, 33, 2, 8], 9, 33, [34], 825404
    )
    passed = (128 * z["delta"] >= [2, 2, 8, 8, 8, 2, 2, 2, 2]) & (
        z["interval"][..., 0] > 0
    )
    z["improved"] = passed[:, :2].all(1)
    z["evidence"] = passed[:, 2:5].all(1) & restored & general
    z["internal"] = (
        z["improved"]
        & z["evidence"]
        & passed[:, 5:].all(1)
        & (z["counts"][:, 0] > z["counts"][:, 3])
    )
    w0 = w[..., 0]
    z.update(
        lost=(~w0 & w[..., 7]).sum(1),
        rescued=(w0 & ~w[..., 7]).sum(1),
        fixedDirect=(w0 & ~w[..., 10]).sum(1),
        harmedDirect=(~w0 & w[..., 10]).sum(1),
    )
    return z


def corruption(actions, target, keep, group, restored):
    # Same diagnostic for every test on the corrupted record.
    w, z = paired(actions, target, keep, group, [1, 2, 3, 4], 6, 30, [], 826004)
    passed = (128 * z["delta"] >= [8, 8, 2, 2, 2]) & (z["interval"][..., 0] > 0)
    z["recovery"] = passed[:, :2].all(1) & restored
    z["advantage"] = z["recovery"] & passed[:, 2:].all(1)
    w0 = w[..., 0]
    z.update(
        lost=(~w0 & w[..., 5]).sum(1),
        gained=(w0 & ~w[..., 5]).sum(1),
        rescued=(w0 & ~w[..., 1]).sum(1),
        hurt=(~w0 & w[..., 1]).sum(1),
    )
    return z
