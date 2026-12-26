"""R2017. Train on the delivery status of the chosen record, only on training paths."""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_policy as model
import torch

source = model.source
PATH = model.PATH.with_name("rtm-autoresearch-2017-reliability-teacher.npz")
TIMES = PATH.with_name("rtm-autoresearch-2017-times.json")
BASELINE = "fe4eb1e89d4481241c6e8ce97d7a8ed1ec0bb33c413022bb2d0e9cced71f63c3"


def status(slot, paths):
    assert paths.shape == slot.shape[:2]
    assert np.all((slot >= 0) & (slot <= 8))
    assert np.all((paths >= 0) & (paths < 256))
    ix = np.maximum(0, slot.astype(int) - 1)
    errors = source.data.run.MASKS[paths[..., None], ix]
    np.testing.assert_array_equal(errors, (paths[..., None] >> ix) & 1)
    return np.where(slot == 0, 0, errors)


def targets(batch):
    _, state, _, valid = batch
    assert valid.shape == (128, 9, 64)
    with (
        np.load(source.PATH, allow_pickle=False) as f,
        np.load(model.train.source.PATH, allow_pickle=False) as d,
    ):
        slot = f["slot"]
        paths = d["paths"]
    np.testing.assert_array_equal(paths, source.data.sample(128, 199601))
    np.testing.assert_array_equal(slot != 0, valid.numpy())
    err = torch.from_numpy(status(slot, paths)).bool()
    _, a, b = state.unbind(-1)
    return torch.where(err, b, a)


def digest(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def prepare(path):
    assert source.sha(model.PATH) == BASELINE
    batch, held, _, weight, order = model.inputs()
    target = targets(batch)
    # Keep the reader, ablations, schedule and all optimizer steps unchanged.
    with patch.object(
        model, "inputs", return_value=(batch, held, target, weight, order)
    ):
        doc, times = model.prepare(path)
    doc.update(trainingTarget=np.array(digest(target)), baseline=np.array(BASELINE))
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(model.base, "PROMPT", model.prompt.PROMPT),
        patch.object(model.base, "WORDS", model.prompt.WORDS),
        patch.object(model.base, "IDS", model.prompt.IDS),
    ):
        doc, times = prepare(Path(sys.argv[1]))
    source.data.data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])
