"""R2202–2203. Use observed recovery probability to modulate confirmation."""

import numpy as np
import rtm_carry_online_current_scalar as scalar
import torch

PATH = scalar.PATH.with_name("rtm-autoresearch-2203-gate.npz")
NAMES = ("soft", "hard", "hold", "fitted")


def split(q, d, z, y):
    all_rows = np.ones_like(y, bool)
    bins = (z < 0.5, z >= 0.5)
    params = np.array(
        [scalar.optimum(scalar.terms(q, d * m, y, all_rows))[0] for m in bins]
    )
    counts = np.array([((d != 0) & m).any((1, 2)).sum() for m in bins])
    return params, counts


def forecast(q, d, z, params):
    assert q.shape == d.shape == z.shape
    assert (z >= -1e-12).all() and (z <= 1 + 1e-12).all()
    z = np.clip(z, 0, 1)
    low = z < 0.5
    a = np.stack(
        (1 - 2 * z, np.where(low, 1.0, -1.0), low.astype(float), np.where(low, *params))
    )
    return np.clip(q + a * d, 0, 1)


def prepare():
    doc = scalar.data.load(scalar.LOCK)
    y = scalar.data.trial.inputs.pair.base.training_targets().numpy()
    params, counts = split(*scalar.inputs(doc, ""), doc["x"][..., 1, 7], y)
    q, d = scalar.inputs(doc, "test_")
    z = doc["test_x"][..., 1, 7]
    p = forecast(q, d, z, params)
    assert p.shape == (4, 384, 9, 64)
    np.testing.assert_array_equal(
        p[:, d == 0], np.broadcast_to(q[d == 0], (4, (d == 0).sum()))
    )
    with np.load(scalar.data.trial.inputs.PATH) as f:
        for arr in p:
            assert (
                scalar.data.trial.inputs.twin.prior.prefix.audit(
                    arr, f["test_steps"], f["test_flips"]
                )[1]
                < 1e-10
            )
    return {
        "source": np.array(scalar.LOCK),
        "names": np.array(NAMES),
        "params": params,
        "counts": counts,
        "forecast": p,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    scalar.model.save(PATH, prepare())
