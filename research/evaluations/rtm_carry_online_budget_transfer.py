"""R3247–3250. Target-free export and port of both frozen writes to GB10."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_spread_transfer as transfer
import torch

model = transfer.model
ROOT = Path("research/results")
SOURCE = ROOT / "rtm-autoresearch-3238-second-predictions.npz"
WEIGHTS = ROOT / "rtm-autoresearch-3207-second-compete.npz"
LOCK = "09b2e9e6623d525538f6524c630ed98ab07b7f1e8b8bba09062f6862fb329211"
EXPORT = ROOT / "rtm-autoresearch-3247-budget-input.npz"
FILES = {
    "2B": "3248-budget-2b",
    "olmo-1b": "3249-budget-olmo",
    "gemma-e2b": "3250-budget-gemma",
}


def export():
    assert model.sha(WEIGHTS) == LOCK
    with np.load(SOURCE) as f, np.load(WEIGHTS) as g:
        assert str(f["weight"]) == LOCK
        return {
            "x": f["rows"],
            "w": g["w_internal"],
            "source": np.array(model.sha(SOURCE)),
            "weights": np.array(LOCK),
        }


def port(checkpoint, name, path, lock):
    assert name in FILES and model.sha(EXPORT) == lock
    with np.load(EXPORT) as f:
        assert (
            set(f.files) == {"x", "w", "source", "weights"}
            and str(f["weights"]) == LOCK
        )
        x, w = f["x"], f["w"]
        assert x.shape == (2, 256, 9, 2, 8) and w.shape == (2, 8, 8)
        assert np.isfinite(x).all() and np.isfinite(w).all() and not x[..., 1, 1].any()
    result = transfer.transfer(Path(checkpoint), name, x, w)
    model.save(Path(path), dict(result, input=np.array(lock)))


if __name__ == "__main__":
    torch.set_num_threads(4)
    if len(sys.argv) == 1:
        model.save(EXPORT, export())
    else:
        port(*sys.argv[1:])
