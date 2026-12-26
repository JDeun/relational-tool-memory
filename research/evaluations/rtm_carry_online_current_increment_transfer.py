"""R3079–3081. Run the existing frozen backbone readers on neutral records and confirmed errors."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_spread_transfer as transfer
import torch

PATH = Path("research/results/rtm-autoresearch-3077-transfer-input.npz")

if __name__ == "__main__":
    torch.set_num_threads(4)
    checkpoint, name, target, lock = sys.argv[1:]
    assert name in transfer.FILES and transfer.model.sha(PATH) == lock
    assert not Path(target).exists()
    with np.load(PATH) as f:
        x, w = f["x"], f["w"]
        assert (
            x.ndim == 3
            and x.shape[1:] == (2, 8)
            and len(x) > 0
            and w.shape == (2, 8, 8)
            and np.isin(x[:, 1, 3], [0, 1]).all()
            and not x[x[:, 1, 3] == 0, 1, 4].any()
        )
        result = transfer.transfer(Path(checkpoint), name, x, w)
    transfer.model.save(Path(target), dict(result, input=np.array(lock)))
