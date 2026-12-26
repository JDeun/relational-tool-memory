"""R2126. Pair the latest experience with the current relation distribution."""

import sys

import numpy as np
import rtm_carry_online_current_train as train
import torch

model = train.model
PATH = train.PATH.with_name("rtm-autoresearch-2126-current-inputs.npz")
HELD = "c51404599615e8b2091922e5c451280b176cd4b7b122b045713f11f723454057"


def features(x, steps, p, values):
    count = (steps[:, :, None] <= np.arange(64)).sum(1)
    previous = np.take_along_axis(
        x, np.maximum(count - 1, 0)[:, None, :, None, None], axis=2
    )
    active = count[:, None, :] > 0
    z, h = values[..., 0], values[..., 1]
    b = np.divide(h, z, out=p.copy(), where=z > 1e-12)
    a = np.divide(p - h, 1 - z, out=p.copy(), where=1 - z > 1e-12)
    relation = np.stack(
        [
            np.ones_like(p),
            z,
            z - previous[..., 1, 1],
            values[..., 3],
            values[..., 4],
            b,
            b - a,
            values[..., 5],
        ],
        axis=-1,
    )
    rows = np.stack([previous[..., 0, :], relation], axis=-2)
    rows = np.where(active[..., None, None], rows, 0.0)
    assert np.isfinite(rows).all() and np.max(np.abs(rows)) < 1 + 1e-8
    at_checks = np.take_along_axis(rows, steps[:, None, :, None, None], axis=2)
    for j in (0, 1, 3, 4, 5, 7):
        np.testing.assert_allclose(
            at_checks[..., 1, j], x[..., 1, j], rtol=0, atol=1e-9
        )
    np.testing.assert_array_equal(at_checks[..., 0, :], x[..., 0, :])
    # Nearly certain recovery makes division by (1-z) numerically unstable.
    # Verify the joint probability first and reuse the archived ratio at checks.
    old = x[..., 1, :]
    cur = at_checks[..., 1, :]
    remain = 1 - old[..., 1]
    np.testing.assert_allclose(
        (cur[..., 5] - cur[..., 6]) * remain,
        (old[..., 5] - old[..., 6]) * remain,
        rtol=0,
        atol=2e-12,
    )
    assert np.max(abs(cur[..., 6] - old[..., 6])[remain > 1e-5]) < 1e-9
    at = (steps[:, :, None] == np.arange(64)).any(1)[:, None, :]
    rows[..., 1, 6] = np.where(at, previous[..., 1, 6], rows[..., 1, 6])
    return rows


def prepare(lock):
    assert model.sha(train.PATH) == lock and model.sha(train.trace.PATH) == HELD
    assert model.sha(train.trace.timeline.PATH) == train.trace.trial.prior.LOCK
    doc = {"train": np.array(lock), "held": np.array(HELD)}
    with np.load(train.trace.timeline.PATH) as f:
        for prefix, path in (("", train.PATH), ("test_", train.trace.PATH)):
            with np.load(path) as data:
                assert str(data["source"]) == train.trace.trial.prior.LOCK
                values = data["values"]
            train.trace.validate(values, prefix)
            x, steps, p = (f[prefix + k] for k in ("x", "steps", "keep"))
            doc[prefix + "x"] = features(x, steps, p, values)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
