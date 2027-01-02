"""R2010. One selected location with marginalization, hard conditioning or replay."""

import numpy as np
import rtm_carry_delivery_endpoint_score as trial
import torch

model = trial.model
PATH = model.PATH.with_name("rtm-autoresearch-2010-conditioning.npz")


def prepare():
    _, loc, s, p, pred, selected = trial.load()
    valid = loc != 0
    fresh = model.prepare()
    with np.load(model.PATH, allow_pickle=False) as f:
        for k, v in fresh.items():
            np.testing.assert_array_equal(f[k], v)
    choice = fresh["choices"][-1]
    index = np.where(choice[..., None] == np.arange(1, 3))
    active = choice > 0
    z = s[-1][index]
    assert (z > 0.5).all()
    assert np.array_equal(loc[index], selected[-1][active])
    conditional = np.zeros((*valid.shape, 2))
    conditional[valid] = fresh["conditional"]
    a, b = conditional[index].T
    hard = p.copy()
    hard[active] = b
    np.testing.assert_allclose(p[active], (1 - z) * a + z * b, rtol=0, atol=2e-12)
    np.testing.assert_array_equal(pred[-1][~active], p[~active])
    return {
        "source": np.array(trial.LOCK),
        "slot": selected[-1],
        "forecast": np.stack([p, hard, pred[-1]]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.data.data.save(PATH, prepare())
