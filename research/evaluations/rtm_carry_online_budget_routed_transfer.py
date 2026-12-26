"""R5283-5284. Transfer the R4476 weights on the exact frozen R5276 inputs."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_transfer as prior
import torch

pred = prior.pred
INPUT = pred.ROOT / "rtm-autoresearch-5283-routed-input.npz"
RESULT = pred.ROOT / "rtm-autoresearch-5284-routed-gemma.npz"
LOCK = "c904c4cc55895c717139b1b30f2005487aa3f33e1137428eba5c871a28dbad7c"


def build():
    assert pred.sha(prior.INPUT) == LOCK
    data, indices = prior.build()
    with np.load(prior.INPUT) as archive:
        assert set(archive.files) == set(data)
        for key, value in data.items():
            np.testing.assert_array_equal(archive[key], value)
    locks = pred.locks()[1]
    weights = []
    for seed, expected in zip(pred.dual.train.SEEDS, locks, strict=True):
        path = pred.MODELS[1].output(seed)
        assert pred.sha(path) == expected
        with np.load(path) as z:
            weights.append(z["w_internal"])
    w = np.stack(weights)
    assert w.shape == (5, 2, 8, 8) and len(data["x"]) == 29283
    assert np.isfinite(w).all() and (w != data["w"]).any(axis=(1, 2, 3)).all()
    return {"x": data["x"], "w": w, "weights": locks}, indices


def verify(path=RESULT):
    data, indices = build()
    with np.load(INPUT) as archive:
        assert set(archive.files) == set(data)
        for key, value in data.items():
            np.testing.assert_array_equal(archive[key], value)
    export = prior.export
    port = export.port
    assert path.name == RESULT.name
    with (
        patch.dict(port.port.FILES, {export.MODEL: "5284-routed-gemma"}),
        patch.object(port, "INPUT", pred.sha(INPUT)),
    ):
        scores, meta = port.read(export.MODEL, data, path.parent)
    panels = []
    for ix in indices:
        block = np.stack([scores[:, :, j] for j in ix])
        assert not block[:, :, 1].any()
        panels.append(block[:, :, 0])
    return panels, meta


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.export:
        assert not INPUT.exists()
        data, _ = build()
        pred.model.save(INPUT, data)
        print("rows", len(data["x"]))
    else:
        print(verify(args.verify)[1])
