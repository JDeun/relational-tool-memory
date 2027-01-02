"""R2891–2893. Run the existing frozen backbone readers on confirmed-error inputs."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_spread_transfer as transfer
import torch

PATH = Path("research/results/rtm-autoresearch-2889-transfer-input.npz")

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
            and (x[:, 1, 3] == 1).all()
        )
        result = transfer.transfer(Path(checkpoint), name, x, w)
    transfer.model.save(Path(target), dict(result, input=np.array(lock)))
