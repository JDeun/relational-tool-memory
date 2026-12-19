"""R2646. Publish features for all allowable verification times without targets."""

import numpy as np
import rtm_carry_online_current_spread_inputs as source
import rtm_carry_online_current_trust_data as data
import torch

model = data.model
PATH = source.PATH.with_name("rtm-autoresearch-2646-responses.npz")


WEIGHTS = PATH.with_name("rtm-autoresearch-2491-joint.npz")
LOCK = "18c4c457f62a3d2399905ae01346847a66227c431365652f950c67ddd199d05b"


def prepare():
    with np.load(source.PATH) as f:
        source.verify(f)
        grid = f["grid"]
        x, j, _ = data.features(f["x"], grid, f["steps"], f["flips"])
        assert x.shape == (256, 9, 4, 2, 8)
        for t in range(4):
            stop = np.full(j.shape[:2], t)
            expected = data.score.previous.choices(grid, stop, {})["updated"]
            np.testing.assert_array_equal(j[:, :, t], expected)
        np.testing.assert_array_equal(x[..., 1, 3], (f["flips"][..., None] >> j) & 1)
    with np.load(WEIGHTS) as w:
        assert model.sha(WEIGHTS) == LOCK
        return {
            "internal": w["internal"],
            "x": x,
            "j": j,
            "source": np.array(model.sha(source.PATH)),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
