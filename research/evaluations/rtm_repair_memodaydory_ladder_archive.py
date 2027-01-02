"""Read the registered support-only endpoints with all links intact."""

import json

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_ladder_collect as capture

TRAIN = "be65402e9f7270957c042e025b0017750e2b3f6d24bca5402bfac121f8098e6a"


def passive(directory):
    path = directory / "recap.json"
    raw = io.load(path, TRAIN)
    metadata = json.loads(path.read_text())
    if not metadata.pop("torch") or metadata != {
        **capture.expected(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Bad capture")
    h = raw["states"]
    if (
        set(raw) != {"states", "lengths"}
        or h.shape != (3, 8, 5, 8, 3072)
        or h.dtype != np.float32
        or not np.isfinite(h).all()
        or raw["lengths"].shape != (3, 8, 8)
        or raw["lengths"].min() <= 0
    ):
        raise ValueError("Wrong endpoint archive")
    return h.transpose(2, 0, 1, 3, 4).reshape(5, 8, 6, 2, 2, 3072), raw["lengths"]
