"""R8591. Enumerate every rereading subset of each actual eight-request queue."""

import numpy as np
import rtm_repair_memodaylimit_data as data


def frontier(initial, repeated, priority):
    """Counts sum across orders, so each row has just one shared choice."""
    if (
        initial.shape != repeated.shape
        or initial.shape != priority.shape
        or initial.shape[-2:] != (32, 8)
        or any(
            a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 32
            for a in (initial, repeated)
        )
        or not np.isfinite(priority).all()
    ):
        raise ValueError("Invalid eight-request outcomes")
    labels = np.arange(256)[:, None]
    bits = (labels >> np.arange(8)) & 1
    gain = repeated.astype(np.int64) - initial.astype(np.int64)
    base = initial.sum(-1, dtype=np.int64)
    scores = base[..., None] + gain @ bits.T
    rank = np.abs(priority).argsort(axis=-1, kind="stable").argsort(axis=-1)
    rows = []
    for k in range(9):
        possible = scores[..., bits.sum(1) == k]
        chosen = ((rank < k) << np.arange(8)).sum(-1)
        actual = np.take_along_axis(scores, chosen[..., None], axis=-1)[..., 0]
        rows.append(
            np.stack(
                (possible.min(-1), possible.mean(-1), actual, possible.max(-1)), axis=-1
            )
        )
    return np.stack(rows, axis=-2)


def movement(a, b, role):
    """Group by truth, then by whether each of the two answers was right."""
    return np.stack(
        [
            ((role == r) & (a == i) & (b == j)).sum((-1, -2))
            for r in (0, 1)
            for i in (0, 1)
            for j in (0, 1)
        ],
        -1,
    ).reshape(*a.shape[:-2], 2, 2, 2)


def report():
    lock = data.prior.read(8588)
    target = data.prior.read(8589)["target"]
    pair = data.prior.read(8585)["test"]
    role = (target != pair[:, 0]).astype(int)
    np.testing.assert_array_equal(target, pair[np.arange(32), role])
    pred = lock["prediction"]
    a = pred[:, :, [1, 21]] == target
    b = pred[:, :, [16, 17]] == target
    shape = (2, 3, 2, 32, 8)
    single = lock["single"][:, :, [0, 2]].reshape(shape)
    scores = frontier(a.sum(-1).reshape(shape), b.sum(-1).reshape(shape), single)
    mean = scores.sum((1, 3)) / (3 * 8192)
    actual = (pred[:, :, [0, 10]] == target).sum(-1).reshape(shape).sum(-1)
    np.testing.assert_array_equal(actual, scores[..., 2, 2])
    transitions = movement(a, b, role)
    reread = lock["mask"][:, :, [0, 10], :, None]
    selected = movement(a, b, np.where(reread, role, -1))
    return {
        "run": 8591,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8585, 8588, 8589, 8590)],
        "models": data.MODELS,
        "arms": ("internal", "linearF"),
        "layout": "Scores by model, seed, reader, queue, budget 0..8, then min, uniform mean, lowest margin, max. Transition counts by model, seed, reader, required source (promise then supplier), single correctness, dual correctness. Oracle knows the labels.",
    }, {
        "scores": scores,
        "mean": mean,
        "transitions": transitions,
        "selected": selected,
        "source": role,
    }


if __name__ == "__main__":
    data.io.save(data.file(8591, "score"), *report())
