"""R8939. Compare audit allocation and conditional editing in paired worlds."""

import numpy as np
import rtm_repair_memodayimpact_data as data

SEED = 893403
HISTORY, FIRST, RANDOM, ALL = range(4)
INTERNAL, SKIP, LATE = range(3)


def _indices(a, shape, limit=2):
    if (
        a.shape != shape
        or a.dtype.kind not in "biu"
        or (a < 0).any()
        or (a >= limit).any()
    ):
        raise ValueError("Invalid shape, type or range for a panel of observed codes")
    return a.astype(np.int64, copy=False)


def _effects(counts):
    """Each resampled world retains both models, all methods and all policies."""
    primary = counts[:, :, FIRST, INTERNAL]
    differences = np.concatenate(
        (
            primary - counts[:, :, HISTORY, INTERNAL],
            primary[..., 2:3] - counts[:, :, FIRST, [SKIP, LATE], 2],
        ),
        axis=-1,
    )
    draws = np.random.default_rng(SEED).integers(128, size=(4096, 128))
    weights = np.zeros((4096, 128), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    bootstrap = differences.transpose(0, 2, 1) @ weights.T / 128
    bounds = np.quantile(bootstrap, [0.025, 0.975], axis=-1)
    return differences.mean(axis=1), np.moveaxis(bounds, 0, -1)


def summarize(ep, lock, truth):
    """Resolve each policy's four frozen predictions before counting hits."""
    group = _indices(ep["group"], (2, 128, 4, 64), 3)
    choice = _indices(ep["choice"], group.shape)
    pred = _indices(lock["pred"], (2, 3, 3, 2, 64, 4))
    source = _indices(truth["source"], (128, 64))
    target = _indices(truth["target"], (128, 64, 4))
    reports = _indices(truth["truth"], (64, 4, 2))
    np.testing.assert_array_equal(target, reports[np.arange(64), :, source])

    # Broadcast model, world, strategy, reader and policy. The last axis is
    # always chronological request order within the selected policy.
    resolved = pred[
        np.arange(2)[:, None, None, None, None],
        np.arange(3)[None, None, None, :, None],
        group[..., None, :],
        choice[..., None, :],
        np.arange(64),
    ]
    correct = resolved == target[None, :, None, None]
    first = correct[..., 0].sum(-1)
    later = correct[..., 1:].sum((-1, -2))
    counts = np.stack([first, later, first + later], axis=-1)
    effect, ci = _effects(counts)
    positive = ci[..., 0] > 0
    return {
        "counts": counts,
        "mean": counts.mean(axis=1),
        "sourceHits": (choice == source[None, :, None]).sum(axis=-1),
        "effect": effect,
        "ci": ci,
        "passed": ((effect[:, [0, 2]] >= 1) & positive[:, [0, 2]]).all(axis=1),
        "edit": ((effect[:, 3:] >= 4) & positive[:, 3:]).all(axis=1),
    }


def report():
    ep = data.read(8935)
    lock = data.read(8938)
    return {
        "run": 8939,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8934, 8939)],
        "seed": SEED,
        "layout": (
            "Counts by model, world, allocation (history, first, random, all), "
            "reader (conditional, skip, late) and requests (first, later, total). "
            "Mean averages over worlds. Source hits count correct choices out of 64. "
            "Effects in hits compare first vs history with the conditional reader "
            "on first, later and total, then conditional vs skip and late on totals "
            "with first allocation. Intervals resample worlds conditional on fixed "
            "questions and readers. All-request allocation uses future information."
        ),
    }, summarize(ep, lock, data.labels(ep["seeds"]))


if __name__ == "__main__":
    data.io.save(data.file(8939, "score"), *report())
