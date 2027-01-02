"""R3052–3054. Frozen cross-backbone reads of neutral post-verification records."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_spread_transfer as transfer
import torch

PATH = Path("research/results/rtm-autoresearch-3051-early-input.npz")

if __name__ == "__main__":
    torch.set_num_threads(4)
    checkpoint, name, target, lock = sys.argv[1:]
    assert (
        name in transfer.FILES
        and transfer.model.sha(PATH) == lock
        and not Path(target).exists()
    )
    with np.load(PATH) as f:
        assert set(f.files) == {"x", "w", "source", "train"}
        x, w = f["x"], f["w"]
        assert (
            x.ndim == 3
            and x.shape[1:] == (2, 8)
            and len(x) > 0
            and w.shape == (2, 8, 8)
        )
        assert np.isfinite(x).all() and np.isfinite(w).all() and not x[:, 1, 4].any()
        result = transfer.transfer(Path(checkpoint), name, x, w)
    transfer.model.save(Path(target), dict(result, input=np.array(lock)))
