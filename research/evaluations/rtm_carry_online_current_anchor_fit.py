"""R2162. Change only the initial stopping rule to posterior error risk."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_conditional as reward
import torch

run = reward.run
select = run.data.trial.select
PATH = reward.PATH.with_name("rtm-autoresearch-2162-anchor-stopping.npz")
WEIGHTS = PATH.with_name("rtm-autoresearch-2162-anchor-weights.npz")
TIME = PATH.with_suffix(".json")


def load(lock):
    x, test, r, _ = reward.load(lock)
    with np.load(select.PATH) as f:
        assert str(f["policies"][4]) == "error"
        for key, v in (("train", x), ("values", test)):
            np.testing.assert_array_equal(f[key][4], v.numpy()[..., 0, 5])
        cut = float(f["cuts"][4])
        assert cut == select.quantile(f["train"][4])
    return x, test, r, cut


OPTIONS = {
    "loader": load,
    "weights_path": WEIGHTS,
    "output": PATH,
    "error_anchor": True,
}


if __name__ == "__main__":
    torch.set_num_threads(4)
    run.fit.main(Path(sys.argv[1]), sys.argv[2], timing=TIME, **OPTIONS)
