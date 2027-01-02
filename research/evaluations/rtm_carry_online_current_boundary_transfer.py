"""R2733–2735. Run previously verified transfer code with R2709 writes."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_spread_transfer as previous
import torch

model = previous.model
NAMES = previous.NAMES
PATH = previous.PATH.with_name("rtm-autoresearch-2731-responses.npz")
FILES = {
    "2B": "2733-response-2b",
    "olmo-1b": "2734-response-olmo",
    "gemma-e2b": "2735-response-gemma",
}


if __name__ == "__main__":
    torch.set_num_threads(4)
    checkpoint, name, target, lock = sys.argv[1:]
    assert name in FILES and model.sha(PATH) == lock
    with np.load(PATH) as f:
        x, w = f["x"], f["internal"]
        assert x.shape == (256, 9, 4, 2, 8) and w.shape == (2, 8, 8)
        out = previous.transfer(Path(checkpoint), name, x, w)
    model.save(Path(target), dict(out, input=np.array(lock)))
