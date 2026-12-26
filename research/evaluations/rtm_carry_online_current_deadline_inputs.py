"""R2295. Export only the three usable development prefix inputs, without labels."""

import numpy as np
import rtm_carry_online_current_deadline_fit as fit
import torch

model = fit.fit.model
PATH = fit.PATH.with_name("rtm-autoresearch-2295-deadline-inputs.npz")


def export():
    _, test, _, cut = fit.anchor.load(fit.SOURCE)
    x = test.numpy()[..., :3, :, :]
    assert x.shape == (384, 9, 3, 2, 8) and np.isfinite(x).all()
    with np.load(fit.WEIGHTS) as w:
        assert float(w["cut"]) == cut and str(w["source"]) == fit.SOURCE
    return {"x": x, "source": np.array(fit.SOURCE)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, export())
